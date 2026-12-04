#!/usr/bin/env python3
"""
INFOCAM - a camera that never writes an unprotected file.

Every photo, clip, and voice memo goes through the same chain before it
touches the SD card:

    sensor/mic ──► RAM ──► [1] faces  : detect (SCRFD + Haar union) ─► blank / blur / pixelate
                           [2] voices : speech-band gate ─► mute / duck
                           [3] meta   : strip | blank | decoy (plausible, self-chosen values)
                           ──► out/   (random filename, no timestamp in the name)
                           ──► vault/ (optional: raw original, public-key encrypted)

Reuses ../scrubber/scrubber.py (face boxes, blur, voice gate, vault, ffmpeg)
and ../scrubber/adversary.py (SCRFD detector). Nothing here needs a network.

Commands
  python infocam.py watch <folder>            # cover faces in every photo the moment it lands in <folder>
  python infocam.py run                       # Pi: shutter-button loop (short press = photo, hold 1 s = clip start/stop)
  python infocam.py live --cam 1 --fullscreen # live protected feed (document camera -> projector)
  python infocam.py photo                     # one protected photo now
  python infocam.py clip --seconds 10         # one protected video+audio clip
  python infocam.py memo --seconds 10         # one protected audio memo
  python infocam.py process <file-or-folder>  # protect existing files (laptop or Pi)

Camera backends: picamera2 (Pi Camera Module 3) is used when importable,
else OpenCV webcam (--cam N). Audio: `arecord` (ALSA, preinstalled on Pi OS).

Settings live in infocam.json next to this file (made on first run).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import secrets
import shutil
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")   # quiet camera-probe warnings
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scrubber"))
import scrubber as S  # noqa: E402  (reused: FaceFinder, blur_faces, voice_gate, vault, ffmpeg)

_SCRUB_BLUR = S.blur_faces   # original, kept so the video hook below never recurses

CFG_PATH = os.path.join(HERE, "infocam.json")
DEFAULT_CFG = {
    "out_dir": os.path.join(HERE, "out"),
    "vault_dir": os.path.join(HERE, "vault"),
    "vault_public_key": os.path.join(HERE, "..", "scrubber", "keys", "vault_public.pem"),
    "keep_raw_in_vault": False,
    "face_detector": "dnn",           # dnn | both | haar   (dnn = SCRFD, 60 fps at 640px on a 4-core CPU; both adds Haar, ~3 fps)
    "face_mode": "blank",             # blank | black | white | blur | pixelate  (blur/pixelate are the HEAVY versions)
    "watch_originals": "vault",       # watch mode: vault (encrypt, needs key) | delete | keep (stays uncovered!)
    "face_pad": 0.35,
    "voice_mode": "mute",             # mute | duck | off
    "voice_threshold_db": 10.0,
    "metadata_mode": "strip",         # strip | blank | decoy
    "redact_regions": [],             # [[x1,y1,x2,y2], ...] as 0-1 fractions of the frame: objects you want gone
    "redact_mode": "blank",           # blank | blur | pixelate  (for redact regions)
    "scribble_opacity": 0.0,          # >0 adds marks.scribble(). Measured: does nothing to OCR below ~0.4 (see README)
    "sign_tag_hex": "",               # 8 hex chars = your invisible ownership mark (marks.sign). "" = off
    "jpeg_quality": 92,
    "photo_size": [2304, 1296],
    "video_size": [1280, 720],
    "video_fps": 30,
    "audio_device": "default",        # arecord -D value, e.g. "plughw:1,0" for a USB mic
    "audio_rate": 48000,
    # decoy metadata: values YOU choose for YOUR OWN files. Never a real third
    # party's device serial, name, or home. Places are ones you want the
    # profile to drift toward (e.g. a library, a park, a cafe you never visit).
    "decoy": {
        "devices": [["Google", "Pixel 7"], ["Apple", "iPhone 13"], ["samsung", "SM-S911B"]],
        "places": [[40.0076, -105.2659], [40.0150, -105.2705], [39.9990, -105.2817]],
        "gps_jitter_m": 60,
        "time_shift_hours": [-36, 36],
        "keep_same_day_part": True    # shifted time stays in the same light (day vs night) as the pixels
    },
    "gpio": {"button": 17, "led_r": 22, "led_g": 27, "led_b": 24, "hold_seconds": 1.0}
}


def load_cfg() -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CFG))
    if os.path.exists(CFG_PATH):
        with open(CFG_PATH) as f:
            user = json.load(f)
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    else:
        with open(CFG_PATH, "w") as f:
            json.dump(cfg, f, indent=2)
    return cfg


def new_name(ext: str) -> str:
    return "ic_" + secrets.token_hex(5) + ext        # the filename leaks nothing


def ram_dir() -> str:
    """Raw captures go to RAM (tmpfs) so an unprotected file never hits the SD card."""
    for d in ("/dev/shm", tempfile.gettempdir()):
        if os.path.isdir(d) and os.access(d, os.W_OK):
            return tempfile.mkdtemp(prefix="infocam_", dir=d)
    return tempfile.mkdtemp(prefix="infocam_")


# ---------------------------------------------------------------------------
# [1] FACES
# ---------------------------------------------------------------------------
class Faces:
    """Union of SCRFD (modern, catches tilt/small/profile) and Haar (AI-free).
    A face found by either one gets covered. Misses, not false alarms, are
    what leaks you, so the camera errs toward covering too much."""

    def __init__(self, detector: str, fast: bool = False):
        self.finders = []
        if detector in ("both", "dnn"):
            try:
                self.finders.append(S.FaceFinder("dnn"))
            except Exception as e:  # model missing
                print(f"[faces] SCRFD unavailable ({e}); falling back to Haar only")
        if detector in ("both", "haar") or not self.finders:
            self.finders.append(S.FaceFinder("haar", fast=fast))

    def find(self, bgr):
        boxes = []
        for f in self.finders:
            boxes += f.find(bgr)
        return S.merge_boxes(boxes)


def _pad_box(box, W, H, pad):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    return (max(0, int(x1 - pad * bw)), max(0, int(y1 - pad * bh * 1.1)),
            min(W, int(x2 + pad * bw)), min(H, int(y2 + pad * bh * 1.3)))


def cover_faces(img, boxes, mode="blank", pad=0.35):
    """blank    : soft oval filled with the area's average colour (default, best measured)
    black/white : hard solid rectangle
    blur        : HEAVY blur (face shrunk to ~4 px wide, then smeared)
    pixelate    : HEAVY pixelate (about 5 blocks across the face)"""
    out = img.copy()
    H, W = img.shape[:2]
    for box in boxes:
        x1, y1, x2, y2 = _pad_box(box, W, H, pad)
        w, h = x2 - x1, y2 - y1
        if w < 4 or h < 4:
            continue
        if mode in ("black", "white"):
            out[y1:y2, x1:x2] = 0 if mode == "black" else 255
            continue
        roi = out[y1:y2, x1:x2]
        if mode == "pixelate":
            n = 5
            small = cv2.resize(roi, (n, max(1, round(n * h / w))), interpolation=cv2.INTER_AREA)
            out[y1:y2, x1:x2] = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
            continue
        if mode == "blur":
            small = cv2.resize(roi, (4, max(1, round(4 * h / w))), interpolation=cv2.INTER_AREA)
            fx = cv2.GaussianBlur(cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC),
                                  (0, 0), max(2, min(w, h) / 6)).astype(np.float32)
        else:  # blank
            fx = np.empty((h, w, 3), np.float32)
            fx[:] = roi.reshape(-1, 3).mean(0)
        mask = np.zeros((h, w), np.float32)
        cv2.ellipse(mask, (w // 2, h // 2), (int(w * 0.48), int(h * 0.48)), 0, 0, 360, 1.0, -1)
        k = max(3, (min(w, h) // 10) | 1)
        mask = cv2.GaussianBlur(mask, (k, k), 0)[..., None]
        out[y1:y2, x1:x2] = (fx * mask + roi.astype(np.float32) * (1 - mask)).astype(np.uint8)
    return out


def redact_regions(img, regions, mode="blank"):
    """Hard-redact fixed regions (an object on the document camera, a screen, a label).
    Rectangles, no feathering: the object is removed, not disguised."""
    if not regions:
        return img
    out = img.copy()
    H, W = img.shape[:2]
    for (a, b, c, d) in regions:
        x1, y1, x2, y2 = int(a * W), int(b * H), int(c * W), int(d * H)
        x1, x2 = sorted((max(0, x1), min(W, x2))); y1, y2 = sorted((max(0, y1), min(H, y2)))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        roi = out[y1:y2, x1:x2]
        if mode == "blank":
            out[y1:y2, x1:x2] = np.uint8(cv2.mean(roi)[:3])
        else:
            out[y1:y2, x1:x2] = _SCRUB_BLUR(roi, [(0, 0, x2 - x1, y2 - y1)], pad=0, mode=mode)
    return out


def protect_frame(img, faces, cfg):
    """The single per-image chain used by photo, clip, and live."""
    boxes = faces.find(img)
    out = cover_faces(img, boxes, cfg["face_mode"], cfg["face_pad"])
    out = redact_regions(out, cfg["redact_regions"], cfg["redact_mode"])
    return finish_pixels(out, cfg), boxes


def finish_pixels(img, cfg):
    """Optional last pixel stages: faint scribble layer, then invisible ownership mark."""
    if cfg.get("scribble_opacity", 0) > 0 or cfg.get("sign_tag_hex"):
        import marks
        if cfg.get("scribble_opacity", 0) > 0:
            img = marks.scribble(img, cfg["scribble_opacity"])
        if cfg.get("sign_tag_hex"):
            img = marks.sign(img, bytes.fromhex(cfg["sign_tag_hex"]))
    return img


# ---------------------------------------------------------------------------
# [3] METADATA
# ---------------------------------------------------------------------------
def _decoy_time(real: dt.datetime, d: dict) -> dt.datetime:
    lo, hi = d["time_shift_hours"]
    for _ in range(50):
        t = real + dt.timedelta(hours=random.uniform(lo, hi), seconds=random.randint(0, 59))
        if not d.get("keep_same_day_part", True):
            return t
        if (7 <= real.hour < 19) == (7 <= t.hour < 19):   # day stays day, night stays night
            return t
    return real


def _decoy_place(d: dict):
    lat, lon = random.choice(d["places"])
    j = d["gps_jitter_m"] / 111_320.0
    return lat + random.gauss(0, j), lon + random.gauss(0, j / max(0.2, np.cos(np.radians(lat))))


def _rational(x: float, den: int = 10000):
    return (int(round(x * den)), den)


def _dms(v: float):
    v = abs(v)
    d = int(v); m = int((v - d) * 60); s = (v - d - m / 60) * 3600
    return ((d, 1), (m, 1), _rational(s, 100))


def build_exif(mode: str, cfg: dict, w: int, h: int, real_time: dt.datetime) -> bytes | None:
    """strip -> no EXIF at all. blank -> only harmless fields. decoy -> plausible
    but false device/time/place chosen from YOUR config."""
    if mode == "strip":
        return None
    import piexif
    zeroth = {piexif.ImageIFD.Orientation: 1}
    exif = {piexif.ExifIFD.PixelXDimension: w, piexif.ExifIFD.PixelYDimension: h,
            piexif.ExifIFD.ColorSpace: 1}
    gps = {}
    info = {"mode": mode}
    if mode == "decoy":
        d = cfg["decoy"]
        make, model = random.choice(d["devices"])
        t = _decoy_time(real_time, d)
        lat, lon = _decoy_place(d)
        ts = t.strftime("%Y:%m:%d %H:%M:%S")
        zeroth.update({piexif.ImageIFD.Make: make, piexif.ImageIFD.Model: model,
                       piexif.ImageIFD.DateTime: ts})
        exif.update({piexif.ExifIFD.DateTimeOriginal: ts, piexif.ExifIFD.DateTimeDigitized: ts,
                     piexif.ExifIFD.ExposureTime: (1, random.choice([60, 120, 250, 500])),
                     piexif.ExifIFD.FNumber: (18, 10),
                     piexif.ExifIFD.ISOSpeedRatings: random.choice([50, 100, 200, 400])})
        gps = {piexif.GPSIFD.GPSLatitudeRef: "N" if lat >= 0 else "S",
               piexif.GPSIFD.GPSLatitude: _dms(lat),
               piexif.GPSIFD.GPSLongitudeRef: "E" if lon >= 0 else "W",
               piexif.GPSIFD.GPSLongitude: _dms(lon)}
        info.update(make=make, model=model, time=ts, lat=round(lat, 5), lon=round(lon, 5))
    blob = piexif.dump({"0th": zeroth, "Exif": exif, "GPS": gps, "1st": {}, "thumbnail": None})
    return blob, info


def write_jpeg(path, img, cfg, real_time):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, cfg["jpeg_quality"]])
    if not ok:
        raise RuntimeError("encode failed")
    data = buf.tobytes()                      # cv2 writes no EXIF: this is "strip"
    meta = {"mode": "strip"}
    built = build_exif(cfg["metadata_mode"], cfg, img.shape[1], img.shape[0], real_time)
    if built:
        import piexif
        import io
        blob, meta = built
        bio = io.BytesIO()
        piexif.insert(blob, data, bio)
        data = bio.getvalue()
    with open(path, "wb") as f:
        f.write(data)
    return meta


def video_meta_args(cfg, real_time):
    """ffmpeg args for container metadata. Always -map_metadata -1 first."""
    args = ["-map_metadata", "-1", "-metadata:s", "handler_name=", "-fflags", "+bitexact"]
    info = {"mode": cfg["metadata_mode"]}
    if cfg["metadata_mode"] == "decoy":
        d = cfg["decoy"]
        t = _decoy_time(real_time, d)
        lat, lon = _decoy_place(d)
        make, model = random.choice(d["devices"])
        iso6709 = f"{lat:+08.4f}{lon:+09.4f}/"
        args += ["-metadata", f"creation_time={t.strftime('%Y-%m-%dT%H:%M:%S.000000Z')}",
                 "-metadata", f"location={iso6709}",
                 "-metadata", f"com.android.manufacturer={make}",
                 "-metadata", f"com.android.model={model}",
                 "-movflags", "use_metadata_tags"]
        info.update(time=t.isoformat(), lat=round(lat, 5), lon=round(lon, 5), make=make, model=model)
    return args, info


# ---------------------------------------------------------------------------
# PIPELINE
# ---------------------------------------------------------------------------
class Pipeline:
    def __init__(self, cfg, fast=False):
        self.cfg = cfg
        os.makedirs(cfg["out_dir"], exist_ok=True)
        self.faces = Faces(cfg["face_detector"], fast=fast)
        self.pub = None
        if cfg["keep_raw_in_vault"]:
            if os.path.exists(cfg["vault_public_key"]):
                self.pub = S._load_public(cfg["vault_public_key"])
                os.makedirs(cfg["vault_dir"], exist_ok=True)
            else:
                print("[vault] no public key; raw originals will be discarded, not kept")

    def _vault(self, raw_path, name):
        if self.pub is not None:
            S.vault_encrypt(raw_path, name, os.path.join(self.cfg["vault_dir"], name + ".vlt"), self.pub)

    # --- photo -----------------------------------------------------------
    def photo_from_array(self, bgr, real_time=None, dst=None):
        real_time = real_time or dt.datetime.now()
        t0 = time.time()
        out, boxes = protect_frame(bgr, self.faces, self.cfg)
        dst = dst or os.path.join(self.cfg["out_dir"], new_name(".jpg"))
        name = os.path.basename(dst)
        if dst.lower().endswith((".jpg", ".jpeg")):
            meta = write_jpeg(dst, out, self.cfg, real_time)
        else:                                   # keep the camera app's format (png/bmp/tif): no EXIF written
            tmp = dst + ".part" + os.path.splitext(dst)[1]
            if not cv2.imwrite(tmp, out):
                raise RuntimeError("write failed")
            os.replace(tmp, dst)
            meta = {"mode": "strip"}
        if self.pub is not None:
            rd = ram_dir()
            rp = os.path.join(rd, "raw.png"); cv2.imwrite(rp, bgr)
            self._vault(rp, name); shutil.rmtree(rd, ignore_errors=True)
        return {"file": dst, "faces": len(boxes), "meta": meta, "sec": round(time.time() - t0, 2)}

    def photo_from_file(self, src):
        img = cv2.imread(src, cv2.IMREAD_COLOR)           # drops source EXIF, applies rotation
        if img is None:
            raise ValueError("unreadable image")
        return self.photo_from_array(img)

    # --- audio -----------------------------------------------------------
    def audio_from_file(self, src, real_time=None):
        ok, sr, ch = S.probe_audio(src)
        if not ok:
            raise ValueError("no audio stream")
        x = S.decode_audio(src, sr, ch)
        frac = 0.0
        if self.cfg["voice_mode"] != "off":
            x, frac = S.voice_gate(x, sr, self.cfg["voice_threshold_db"], self.cfg["voice_mode"])
        name = new_name(".m4a")
        dst = os.path.join(self.cfg["out_dir"], name)
        subprocess.run([S.ffmpeg_exe(), "-v", "error", "-y", "-f", "f32le", "-ar", str(sr),
                        "-ac", str(ch), "-i", "pipe:0", "-map_metadata", "-1",
                        "-c:a", "aac", "-b:a", "128k", dst],
                       input=np.ascontiguousarray(x, np.float32).tobytes(), check=True)
        self._vault(src, name)
        return {"file": dst, "voice_pct_muted": round(100 * frac, 1), "meta": {"mode": "strip"}}

    # --- video -----------------------------------------------------------
    def video_from_file(self, src, real_time=None):
        real_time = real_time or dt.datetime.now()
        name = new_name(".mp4")
        dst = os.path.join(self.cfg["out_dir"], name)
        rd = ram_dir()
        try:
            mid = os.path.join(rd, "mid.mp4")
            # scrub_video: per-frame boxes + BoxHold, voice gate on the soundtrack
            vm = self.cfg["voice_mode"]
            thr = 999.0 if vm == "off" else self.cfg["voice_threshold_db"]   # 999 dB = gate never opens
            with _BoxAdapter(self.faces, self.cfg) as finder:
                stats = S.scrub_video(src, mid, finder, thr, "duck" if vm == "duck" else "mute",
                                      hold=8, progress=False)
            margs, meta = video_meta_args(self.cfg, real_time)
            subprocess.run([S.ffmpeg_exe(), "-v", "error", "-y", "-i", mid, "-c", "copy",
                            *margs, dst], check=True)
        finally:
            shutil.rmtree(rd, ignore_errors=True)
        self._vault(src, name)
        return {"file": dst, **stats, "meta": meta}


class _BoxAdapter:
    """scrub_video() calls finder.find() then the module-level S.blur_faces().
    video_from_file() swaps S.blur_faces for our cover mode while it runs, then restores it."""

    def __init__(self, faces, cfg):
        self.faces, self.cfg = faces, cfg

    def find(self, bgr):
        return self.faces.find(bgr)

    def __enter__(self):
        cfg = self.cfg
        S.blur_faces = lambda img, boxes, *a, **k: finish_pixels(redact_regions(
            cover_faces(img, boxes, cfg["face_mode"], cfg["face_pad"]), cfg["redact_regions"], cfg["redact_mode"]), cfg)
        return self

    def __exit__(self, *exc):
        S.blur_faces = _SCRUB_BLUR


# ---------------------------------------------------------------------------
# HARDWARE: camera, mic, button, LED
# ---------------------------------------------------------------------------
def _backends():
    if sys.platform.startswith("win"):
        return [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)]
    if sys.platform == "darwin":
        return [("AVFOUNDATION", cv2.CAP_AVFOUNDATION)]
    return [("ANY", cv2.CAP_ANY)]


def _open_cap(i, backend=None):
    """Try each Windows driver path (DirectShow, then Media Foundation). Document cameras
    often send a few empty frames while waking up, so give each one up to ~2 s."""
    for name, be in _backends():
        if backend and name != backend:
            continue
        cap = cv2.VideoCapture(i, be)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # most doc cams only do HD in MJPG
        for _ in range(20):
            ok, f = cap.read()
            if ok and f is not None and f.size and f.mean() > 0:
                cap.backend_name = name
                return cap
            time.sleep(0.1)
        cap.release()
    return None


def list_cams(max_index=8):
    found = []
    for i in range(max_index):
        cap = _open_cap(i)
        if cap is not None:
            ok, f = cap.read()
            found.append((i, f.shape[1] if ok else 0, f.shape[0] if ok else 0, getattr(cap, "backend_name", "?")))
            cap.release()
    return found


class Camera:
    def __init__(self, cfg, cam_index=-1):
        """cam_index -1 = auto: use the highest-numbered working camera
        (a plugged-in USB doc cam is usually numbered after the built-in webcam)."""
        self.cfg = cfg
        self.picam = None
        self.cap = None
        self.index = None
        if sys.platform.startswith("linux"):
            try:
                from picamera2 import Picamera2
                self.picam = Picamera2()
                self.still_cfg = self.picam.create_still_configuration(
                    main={"size": tuple(cfg["photo_size"]), "format": "RGB888"})  # RGB888 = BGR byte order
                self.video_cfg = self.picam.create_video_configuration(
                    main={"size": tuple(cfg["video_size"]), "format": "RGB888"},
                    controls={"FrameRate": cfg["video_fps"]})
                self.picam.configure(self.still_cfg)
                self.picam.start()
                time.sleep(1.0)                                   # auto-exposure settle
                print("[camera] picamera2")
                return
            except Exception:
                self.picam = None
        cams = list_cams()
        print("[camera] found:", ", ".join(f"--cam {i} ({w}x{h}, {be})" for i, w, h, be in cams) or "none")
        if not cams:
            raise RuntimeError("no camera found. Plug it in, close HoverCam Flex / Zoom / Teams, and try again.")
        idxs = [c[0] for c in cams]
        if cam_index >= 0 and cam_index not in idxs:
            print(f"[camera] --cam {cam_index} not available, using auto")
            cam_index = -1
        self.cams = idxs
        self.open(idxs[-1] if cam_index < 0 else cam_index)

    def open(self, i):
        if self.cap is not None:
            self.cap.release()
        self.cap = _open_cap(i)
        if self.cap is None:
            raise RuntimeError(f"camera {i} stopped responding")
        self.index = i
        # ask for HD; the camera picks the closest it supports
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        print(f"[camera] using --cam {i}")

    def next_cam(self):
        if self.picam or len(self.cams) < 2:
            return
        self.open(self.cams[(self.cams.index(self.index) + 1) % len(self.cams)])

    def frame(self):
        """One current frame (live mode)."""
        if self.picam:
            return self.picam.capture_array("main")
        ok, f = self.cap.read()
        if not ok:
            raise RuntimeError("camera stopped sending frames")
        return f

    def still(self):
        if self.picam:
            return self.picam.capture_array("main")
        for _ in range(5):
            self.cap.read()                                   # flush stale frames
        ok, f = self.cap.read()
        if not ok:
            raise RuntimeError("capture failed")
        return f

    def record(self, path, seconds, stop_flag=None):
        """Raw video (no audio) to path, which must be in RAM."""
        if self.picam:
            from picamera2.encoders import H264Encoder
            from picamera2.outputs import FfmpegOutput
            self.picam.stop(); self.picam.configure(self.video_cfg)
            self.picam.start_recording(H264Encoder(bitrate=8_000_000), FfmpegOutput(path))
            _wait(seconds, stop_flag)
            self.picam.stop_recording()
            self.picam.configure(self.still_cfg); self.picam.start()
            return
        W, H = self.cfg["video_size"]
        fps = self.cfg["video_fps"]
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        t_end = time.time() + seconds
        while time.time() < t_end and not (stop_flag and stop_flag()):
            ok, f = self.cap.read()
            if ok:
                vw.write(cv2.resize(f, (W, H)))
        vw.release()


def _wait(seconds, stop_flag):
    t_end = time.time() + seconds
    while time.time() < t_end and not (stop_flag and stop_flag()):
        time.sleep(0.05)


def start_arecord(cfg, path, seconds):
    return subprocess.Popen(["arecord", "-q", "-D", cfg["audio_device"], "-f", "S16_LE",
                             "-r", str(cfg["audio_rate"]), "-c", "1", "-d", str(int(seconds)), path])


def mux(video, audio, out):
    subprocess.run([S.ffmpeg_exe(), "-v", "error", "-y", "-i", video, "-i", audio,
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-shortest", out],
                   check=True)


class Led:
    COLORS = {"ready": (0, 1, 0), "busy": (1, 0.4, 0), "rec": (1, 0, 0), "err": (1, 0, 1), "off": (0, 0, 0)}

    def __init__(self, g):
        try:
            from gpiozero import RGBLED
            self.led = RGBLED(g["led_r"], g["led_g"], g["led_b"])
        except Exception:
            self.led = None

    def set(self, state):
        if self.led:
            self.led.color = self.COLORS[state]
        print(f"[led] {state}")


# ---------------------------------------------------------------------------
# COMMANDS
# ---------------------------------------------------------------------------
def do_clip(pipe, cam, cfg, seconds, stop_flag=None, led=None):
    rd = ram_dir()
    try:
        v, a, m = (os.path.join(rd, n) for n in ("v.mp4", "a.wav", "m.mp4"))
        rec = start_arecord(cfg, a, seconds) if shutil.which("arecord") else None
        if led: led.set("rec")
        t = dt.datetime.now()
        cam.record(v, seconds, stop_flag)
        if rec:
            rec.terminate(); rec.wait()
        if led: led.set("busy")
        src = v
        if rec and os.path.exists(a) and os.path.getsize(a) > 1000:
            mux(v, a, m); src = m
        return pipe.video_from_file(src, t)
    finally:
        shutil.rmtree(rd, ignore_errors=True)


def do_memo(pipe, cfg, seconds):
    rd = ram_dir()
    try:
        a = os.path.join(rd, "a.wav")
        start_arecord(cfg, a, seconds).wait()
        return pipe.audio_from_file(a)
    finally:
        shutil.rmtree(rd, ignore_errors=True)


def cmd_process(pipe, path):
    paths = [path] if os.path.isfile(path) else [os.path.join(dp, f) for dp, _, fs in os.walk(path) for f in sorted(fs)]
    log = []
    for p in paths:
        ext = os.path.splitext(p)[1].lower()
        try:
            if ext in S.IMAGE_EXT:
                r = pipe.photo_from_file(p)
            elif ext in S.VIDEO_EXT:
                r = pipe.video_from_file(p)
            elif ext in S.AUDIO_EXT:
                r = pipe.audio_from_file(p)
            else:
                continue
        except Exception as e:
            r = {"error": str(e)}
        r["source"] = p
        print(json.dumps(r))
        log.append(r)
    with open(os.path.join(pipe.cfg["out_dir"], "process_log.json"), "w") as f:
        json.dump(log, f, indent=2)


def cmd_run(pipe, cfg, cam):
    from gpiozero import Button
    from signal import pause
    g = cfg["gpio"]
    led = Led(g)
    btn = Button(g["button"], pull_up=True, bounce_time=0.05, hold_time=g["hold_seconds"])
    state = {"recording": False, "held": False, "stop": False}

    def on_held():
        state["held"] = True
        if state["recording"]:
            state["stop"] = True
            return
        state["recording"] = True; state["stop"] = False
        try:
            print(json.dumps(do_clip(pipe, cam, cfg, 600, lambda: state["stop"], led)))
            led.set("ready")
        except Exception as e:
            print("clip error:", e); led.set("err")
        state["recording"] = False

    def on_released():
        if state["held"]:
            state["held"] = False
            return
        if state["recording"]:
            return
        led.set("busy")
        try:
            print(json.dumps(pipe.photo_from_array(cam.still())))
            led.set("ready")
        except Exception as e:
            print("photo error:", e); led.set("err")

    btn.when_held = lambda: __import__("threading").Thread(target=on_held, daemon=True).start()
    btn.when_released = on_released
    led.set("ready")
    print("INFOCAM ready. Tap = photo, hold 1 s = start clip, hold again = stop. Ctrl+C quits.")
    pause()


def cmd_live(pipe, cfg, cam, fullscreen=False, preview="normal"):
    """Live camera window. SAVED photos and clips are always face-covered.
    The PREVIEW can be:
      normal  : looks like a normal camera; green outlines show what will be covered
      covered : shows exactly what gets saved (use this when the window is on a projector)
    Keys (click the window first so it has focus):
      space = save covered photo   p = switch preview normal/covered   n = next camera
      v = start/stop covered clip  f = fullscreen   q or Esc or the window X = quit
    The uncovered frame only ever exists in memory; it is never written to disk."""
    win = "INFOCAM  (saved photos are always covered)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    if fullscreen:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    print("Click the camera window, then: space = save, p = preview normal/covered, n = next camera, q/Esc = quit")
    hold = S.BoxHold(6)
    writer, clip_path, t_fps, n = None, None, time.time(), 0
    fps_txt, flash, flash_until = "", "", 0.0

    def covered(frame, boxes):
        # union of tracked boxes and a fresh full detection: a face seen in either gets covered
        both = S.merge_boxes(list(boxes) + pipe.faces.find(frame))
        return finish_pixels(redact_regions(cover_faces(frame, both, cfg["face_mode"], cfg["face_pad"]),
                                            cfg["redact_regions"], cfg["redact_mode"]), cfg), len(both)

    try:
        while True:
            frame = cam.frame()
            boxes = hold.update(pipe.faces.find(frame))
            if preview == "covered" or writer is not None:
                cov = redact_regions(cover_faces(frame, boxes, cfg["face_mode"], cfg["face_pad"]),
                                     cfg["redact_regions"], cfg["redact_mode"])
                if writer is not None:
                    writer.write(cov)
            if preview == "covered":
                show = cov.copy()
            else:
                show = frame.copy()
                H, W = frame.shape[:2]
                for bx in boxes:
                    x1, y1, x2, y2 = _pad_box(bx, W, H, cfg["face_pad"])
                    cv2.rectangle(show, (x1, y1), (x2, y2), (0, 255, 0), 2)
            n += 1
            if time.time() - t_fps > 1:
                fps_txt = (f"cam {cam.index}  {n / (time.time() - t_fps):.0f} fps  faces {len(boxes)}  "
                           f"preview: {preview.upper()}" + ("  REC" if writer else ""))
                t_fps, n = time.time(), 0
            cv2.rectangle(show, (0, 0), (show.shape[1], 64), (0, 0, 0), -1)
            cv2.putText(show, fps_txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(show, "[space] save covered  [p] preview  [n] next cam  [q] quit",
                        (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            if time.time() < flash_until:
                cv2.putText(show, flash, (10, show.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
            cv2.imshow(win, show)
            k = cv2.waitKey(1) & 0xFF
            try:
                closed = cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1
            except cv2.error:
                closed = True
            if k in (ord("q"), ord("Q"), 27) or closed:
                break
            if k == ord("p"):
                preview = "covered" if preview == "normal" else "normal"
            if k == ord("n"):
                cam.next_cam(); hold = S.BoxHold(6)
            if k == ord(" "):
                out, nf = covered(frame, boxes)
                dst = os.path.join(cfg["out_dir"], new_name(".jpg"))
                meta = write_jpeg(dst, out, cfg, dt.datetime.now())
                print(json.dumps({"file": dst, "faces_covered": nf, "meta": meta}))
                flash, flash_until = f"SAVED (covered {nf} face{'s' if nf != 1 else ''})", time.time() + 1.5
            if k == ord("c"):
                cfg["redact_regions"] = []
            if k == ord("f"):
                fs = cv2.getWindowProperty(win, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
                cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL if fs else cv2.WINDOW_FULLSCREEN)
            if k == ord("v"):
                if writer is None:
                    rd = ram_dir(); clip_path = os.path.join(rd, "live.mp4")
                    writer = cv2.VideoWriter(clip_path, cv2.VideoWriter_fourcc(*"mp4v"), 10,
                                             (frame.shape[1], frame.shape[0]))
                    t_clip_start = dt.datetime.now()
                    flash, flash_until = "RECORDING (covered)", time.time() + 1.5
                else:
                    writer.release(); writer = None
                    dst = os.path.join(cfg["out_dir"], new_name(".mp4"))
                    margs, meta = video_meta_args(cfg, t_clip_start)
                    subprocess.run([S.ffmpeg_exe(), "-v", "error", "-y", "-i", clip_path, "-c:v", "libx264",
                                    "-pix_fmt", "yuv420p", *margs, dst], check=True)
                    shutil.rmtree(os.path.dirname(clip_path), ignore_errors=True)
                    print(json.dumps({"file": dst, "meta": meta}))
                    flash, flash_until = "CLIP SAVED", time.time() + 1.5
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        if cam.cap is not None:
            cam.cap.release()
        print("closed. Photos are in", cfg["out_dir"])


def _stable(path, wait=0.6):
    """True once the camera app has finished writing (size unchanged and file readable)."""
    try:
        s1 = os.path.getsize(path); time.sleep(wait); s2 = os.path.getsize(path)
        return s1 == s2 and s1 > 0
    except OSError:
        return False


def cmd_watch(pipe, cfg, folder, poll=0.5):
    """Point this at the folder HoverCam Flex / Windows Camera / Photo Booth export /
    any capture app saves into. Every new photo is face-covered IN PLACE (same name,
    same folder), so whatever opens that folder next only ever sees the covered version.
    The uncovered original goes to the encrypted vault (default), is deleted, or is kept.
    Honest limit: the capture app wrote the raw file first, so it existed on disk for
    about a second. Use `live` instead if it must never touch the disk."""
    folder = os.path.abspath(os.path.expanduser(folder))
    os.makedirs(folder, exist_ok=True)
    orig_mode = cfg.get("watch_originals", "vault")
    pub = None
    if orig_mode == "vault":
        if os.path.exists(cfg["vault_public_key"]):
            pub = S._load_public(cfg["vault_public_key"])
            os.makedirs(cfg["vault_dir"], exist_ok=True)
        else:
            print("!! no vault public key found (run: python ../scrubber/scrubber.py keygen).")
            print("!! originals will be DELETED after covering. Use --originals keep to keep them uncovered.")
            orig_mode = "delete"
    done = {}                                    # path -> mtime we wrote, so we skip our own output
    for f in os.listdir(folder):                 # pre-existing files are left alone
        done[os.path.join(folder, f)] = None
    print(f"WATCHING {folder}  (faces: {cfg['face_mode']}, originals: {orig_mode}). Ctrl+C stops.")
    led = Led(cfg["gpio"])
    led.set("ready")
    try:
        while True:
            for f in sorted(os.listdir(folder)):
                p = os.path.join(folder, f)
                ext = os.path.splitext(f)[1].lower()
                if ext not in S.IMAGE_EXT or f.startswith(".") or ".part" in f or not os.path.isfile(p):
                    continue
                if p in done and (done[p] is None or done[p] == os.path.getmtime(p)):
                    continue
                if not _stable(p):
                    continue
                led.set("busy")
                try:
                    img = cv2.imread(p, cv2.IMREAD_COLOR)
                    if img is None:
                        continue
                    if orig_mode == "vault":
                        S.vault_encrypt(p, f, os.path.join(cfg["vault_dir"], f + "." + secrets.token_hex(3) + ".vlt"), pub)
                    if orig_mode == "keep":
                        keep = os.path.join(os.path.dirname(folder), "infocam_originals_UNCOVERED")
                        os.makedirs(keep, exist_ok=True)
                        shutil.copy2(p, os.path.join(keep, f))
                    r = pipe.photo_from_array(img, dst=p)            # overwrite in place
                    done[p] = os.path.getmtime(p)
                    r["originals"] = orig_mode
                    print(json.dumps(r))
                    led.set("ready")
                except Exception as e:
                    print("error on", f, e); led.set("err")
            time.sleep(poll)
    except KeyboardInterrupt:
        led.set("off")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["watch", "live", "cams", "photo", "run", "clip", "memo", "process"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--cam", type=int, default=-1, help="camera number; default = auto (highest-numbered working camera)")
    ap.add_argument("--originals", choices=["vault", "delete", "keep"],
                    help="watch: what happens to the uncovered original (default from infocam.json)")
    ap.add_argument("--faces", choices=["blank", "black", "white", "blur", "pixelate"])
    ap.add_argument("--meta", choices=["strip", "blank", "decoy"])
    ap.add_argument("--voice", choices=["mute", "duck", "off"])
    ap.add_argument("--detector", choices=["both", "dnn", "haar"])
    ap.add_argument("-o", "--out")
    ap.add_argument("--redact", action="append", metavar="X1,Y1,X2,Y2",
                    help="hide a region (0-1 fractions), repeatable. e.g. --redact 0.3,0.4,0.7,0.9")
    ap.add_argument("--scribble", type=float, help="faint scribble opacity, e.g. 0.03")
    ap.add_argument("--sign", metavar="HEX8", help="invisible ownership tag, e.g. 1a2b3c4d")
    ap.add_argument("--preview", choices=["normal", "covered"], default="normal",
                    help="live: what the window shows. Saved photos are always covered.")
    ap.add_argument("--fullscreen", action="store_true", help="live: fill the screen/projector")
    a = ap.parse_args()
    cfg = load_cfg()
    for k, v in (("face_mode", a.faces), ("metadata_mode", a.meta), ("voice_mode", a.voice),
                 ("face_detector", a.detector), ("out_dir", a.out)):
        if v:
            cfg[k] = v
    if a.scribble is not None:
        cfg["scribble_opacity"] = a.scribble
    if a.sign:
        cfg["sign_tag_hex"] = a.sign
    for r in a.redact or []:
        cfg["redact_regions"].append([float(v) for v in r.split(",")])
    pipe = Pipeline(cfg, fast=a.cmd in ("run", "clip", "live"))
    if a.originals:
        cfg["watch_originals"] = a.originals
    if a.cmd == "cams":
        cams = list_cams()
        for i, w, h, be in cams:
            print(f"--cam {i}: {w}x{h} via {be}")
        if len(cams) < 2:
            print("Only one camera answered. If the HoverCam is plugged in: close HoverCam Flex (check the system tray too),")
            print("unplug/replug it straight into the PC (not a hub), wait 10 s, and run this again.")
        return
    if a.cmd == "watch":
        if not a.path:
            sys.exit("watch needs the folder your camera app saves into")
        return cmd_watch(pipe, cfg, a.path)
    if a.cmd == "process":
        if not a.path:
            sys.exit("process needs a file or folder")
        return cmd_process(pipe, a.path)
    if a.cmd == "memo":
        return print(json.dumps(do_memo(pipe, cfg, a.seconds)))
    cam = Camera(cfg, a.cam)
    if a.cmd == "photo":
        print(json.dumps(pipe.photo_from_array(cam.still())))
    elif a.cmd == "live":
        cmd_live(pipe, cfg, cam, a.fullscreen, a.preview)
    elif a.cmd == "clip":
        print(json.dumps(do_clip(pipe, cam, cfg, a.seconds)))
    else:
        cmd_run(pipe, cfg, cam)


if __name__ == "__main__":
    main()
