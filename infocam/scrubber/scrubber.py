#!/usr/bin/env python3
"""
THE SCRUBBER - offline privacy node, Tier 0 (AI-free).

One software core, two front doors:
  FILE mode : python scrubber.py file  <file-or-folder> [-o scrubbed/]
  LIVE mode : python scrubber.py live  [--source 0]

Plus the key ceremony and the restore node:
  python scrubber.py keygen                     # makes keys/vault_public.pem + keys/vault_private.pem
  python scrubber.py restore vault/ -o restored/ --key /path/to/vault_private.pem

What Tier 0 does
  * Faces : OpenCV Haar cascades (Viola-Jones, 2001). No neural net. Found
            faces get a heavy feathered blur.
  * Voice : classic energy + spectral-band + zero-crossing gate in the
            300-3400 Hz speech band. Detected speech slices are muted/ducked.
  * Metadata: outputs are re-encoded from pixels/samples only, so EXIF/GPS,
            ID3 tags, and container metadata are dropped.
  * Vault : the untouched original is encrypted (RSA-3072-OAEP wrapped
            AES-256-GCM, chunked) into vault/. The Scrubber only holds the
            PUBLIC key, so a seized Scrubber cannot open its own vault.
            Only the restore node (holding the private key) can.

Honesty notes (read these before the demo)
  * Blur is ONE-WAY. Restore does NOT un-blur pixels; it decrypts the kept
    original. If you lose the private key, the original is gone.
  * Haar misses faces (profiles, tilt, small, dark, masked). measure.py
    quantifies exactly how many versus a modern detector. Missed faces are
    left unblurred. Box "hold" across video frames reduces flicker misses
    but cannot fix faces Haar never sees.
  * The voice gate mutes speech-band ENERGY. It does not know whose voice it
    is, will also mute singing / some music / some noise, and can miss quiet
    or whispered speech. It is a gate, not a voice recognizer.
  * Everything here runs with wifi off. No accounts, no cloud.
"""

from __future__ import annotations

import argparse
import csv
import getpass
import io
import json
import os
import re
import secrets
import struct
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_KEYS = os.path.join(HERE, "keys")

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm", ".3gp"}
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma"}


# ---------------------------------------------------------------------------
# ffmpeg (bundled binary from imageio-ffmpeg, so no system install needed)
# ---------------------------------------------------------------------------
def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def probe_audio(path: str) -> tuple[bool, int, int]:
    """Return (has_audio, sample_rate, channels) by parsing ffmpeg's banner."""
    p = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", path],
                       capture_output=True, text=True, errors="replace")
    m = re.search(r"Stream #\S+.*?Audio: [^\n]*?(\d+) Hz, ([^,\n]+)", p.stderr)
    if not m:
        return False, 0, 0
    sr = int(m.group(1))
    lay = m.group(2).strip()
    if lay.startswith("mono"):
        ch = 1
    elif lay.startswith("stereo"):
        ch = 2
    else:
        mm = re.match(r"(\d+)", lay)
        ch = int(mm.group(1)) if mm else 2
    return True, sr, max(1, min(ch, 2))


def decode_audio(path: str, sr: int, ch: int) -> np.ndarray:
    p = subprocess.run([ffmpeg_exe(), "-v", "error", "-i", path, "-vn",
                        "-f", "f32le", "-ac", str(ch), "-ar", str(sr), "pipe:1"],
                       capture_output=True, check=True)
    return np.frombuffer(p.stdout, dtype=np.float32).reshape(-1, ch).copy()


def encode_audio(samples: np.ndarray, sr: int, out_path: str):
    ch = samples.shape[1]
    ext = os.path.splitext(out_path)[1].lower()
    codec = {".wav": ["-c:a", "pcm_s16le"], ".flac": ["-c:a", "flac"]}.get(
        ext, ["-c:a", "libmp3lame", "-b:a", "192k"])
    subprocess.run([ffmpeg_exe(), "-v", "error", "-y", "-f", "f32le",
                    "-ar", str(sr), "-ac", str(ch), "-i", "pipe:0",
                    "-map_metadata", "-1", *codec, out_path],
                   input=np.ascontiguousarray(samples, np.float32).tobytes(),
                   check=True)


# ---------------------------------------------------------------------------
# FACES: Haar cascade (AI-free) + optional DNN detector
# ---------------------------------------------------------------------------
class FaceFinder:
    """detector='haar' (Tier 0, AI-free) or 'dnn' (SCRFD, needs get_models.py)."""

    def __init__(self, detector: str = "haar", det_max_side: int = 960,
                 scale_factor: float = 1.1, fast: bool = False):
        """fast=True (live/video): coarser pyramid and the profile cascade runs on
        one side per call, alternating. BoxHold bridges the gaps."""
        self.detector = detector
        self.det_max_side = det_max_side
        self.scale_factor = scale_factor
        self.fast = fast
        self._tick = 0
        if detector == "haar":
            base = cv2.data.haarcascades
            self.frontal = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
            self.frontal2 = cv2.CascadeClassifier(base + "haarcascade_frontalface_alt2.xml")
            self.profile = cv2.CascadeClassifier(base + "haarcascade_profileface.xml")
            if self.frontal.empty() or self.profile.empty():
                raise RuntimeError("Haar cascades not found inside OpenCV install")
        elif detector == "dnn":
            from adversary import SCRFD
            self.scrfd = SCRFD()
        else:
            raise ValueError(detector)

    def find(self, bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
        h, w = bgr.shape[:2]
        if self.detector == "dnn":
            return [tuple(int(v) for v in f.box) for f in self.scrfd.detect(bgr)]
        s = min(1.0, self.det_max_side / max(h, w))
        small = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else bgr
        gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        sh, sw = gray.shape
        mn = max(24 if self.fast else 20, int(0.03 * min(sh, sw)))
        kw = dict(scaleFactor=self.scale_factor, minNeighbors=5, minSize=(mn, mn))
        boxes = []
        for casc in (self.frontal, self.frontal2):
            for (x, y, bw, bh) in casc.detectMultiScale(gray, **kw):
                boxes.append((x, y, x + bw, y + bh))
        self._tick += 1
        if not self.fast or self._tick % 2 == 0:
            for (x, y, bw, bh) in self.profile.detectMultiScale(gray, **kw):
                boxes.append((x, y, x + bw, y + bh))
        if not self.fast or self._tick % 2 == 1:
            flip = cv2.flip(gray, 1)                   # profile cascade only sees one side
            for (x, y, bw, bh) in self.profile.detectMultiScale(flip, **kw):
                boxes.append((sw - (x + bw), y, sw - x, y + bh))
        boxes = merge_boxes(boxes)
        return [(int(a / s), int(b / s), int(c / s), int(d / s)) for a, b, c, d in boxes]


def _iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _contained(small, big) -> float:
    x1, y1, x2, y2 = max(small[0], big[0]), max(small[1], big[1]), min(small[2], big[2]), min(small[3], big[3])
    a = (small[2] - small[0]) * (small[3] - small[1])
    return max(0, x2 - x1) * max(0, y2 - y1) / a if a > 0 else 0.0


def merge_boxes(boxes, thr: float = 0.3):
    """Largest-first; drop boxes that overlap or sit mostly inside a kept one."""
    out = []
    for b in sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
        if all(_iou(b, o) < thr and _contained(b, o) < 0.6 for o in out):
            out.append(b)
    return out


class BoxHold:
    """Keep a box alive for N frames after Haar loses it (cuts flicker misses)."""

    def __init__(self, hold: int = 8):
        self.hold = hold
        self.tracks: list[list] = []   # [box, ttl]

    def update(self, boxes):
        new = [[b, self.hold] for b in boxes]
        for b, ttl in self.tracks:
            if ttl > 1 and all(_iou(b, n[0]) < 0.2 for n in new):
                new.append([b, ttl - 1])
        self.tracks = new
        return [t[0] for t in self.tracks]


def blur_faces(img: np.ndarray, boxes, pad: float = 0.30, mode: str = "blur") -> np.ndarray:
    """Heavy feathered elliptical blur (or pixelate). One-way: cannot be undone."""
    out = img.copy()
    H, W = img.shape[:2]
    for (x1, y1, x2, y2) in boxes:
        bw, bh = x2 - x1, y2 - y1
        x1 = max(0, int(x1 - pad * bw)); x2 = min(W, int(x2 + pad * bw))
        y1 = max(0, int(y1 - pad * bh)); y2 = min(H, int(y2 + pad * bh * 1.2))
        w, h = x2 - x1, y2 - y1
        if w < 4 or h < 4:
            continue
        roi = out[y1:y2, x1:x2]
        if mode == "pixelate":
            small = cv2.resize(roi, (max(1, w // 14), max(1, h // 14)), interpolation=cv2.INTER_AREA)
            fx = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            # downsample -> upsample -> Gaussian: equivalent to a very wide
            # Gaussian kernel but fast enough for live video
            small = cv2.resize(roi, (max(1, w // 10), max(1, h // 10)), interpolation=cv2.INTER_AREA)
            fx = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
            k = max(3, (min(w, h) // 6) | 1)
            fx = cv2.GaussianBlur(fx, (k, k), 0)
        mask = np.zeros((h, w), np.float32)
        cv2.ellipse(mask, (w // 2, h // 2), (int(w * 0.48), int(h * 0.48)), 0, 0, 360, 1.0, -1)
        fk = max(3, (min(w, h) // 8) | 1)
        mask = cv2.GaussianBlur(mask, (fk, fk), 0)[..., None]
        out[y1:y2, x1:x2] = (fx * mask + roi * (1 - mask)).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# VOICE: energy / band-ratio / zero-crossing gate (AI-free VAD)
# ---------------------------------------------------------------------------
def voice_mask(mono: np.ndarray, sr: int, thr_db: float = 10.0,
               band=(300.0, 3400.0)) -> tuple[np.ndarray, int]:
    """Return (per-hop boolean speech mask, hop) for a mono float signal."""
    frame = int(0.030 * sr)
    hop = int(0.010 * sr)
    if len(mono) < frame:
        return np.zeros(0, bool), hop
    n = 1 + (len(mono) - frame) // hop
    win = np.hanning(frame).astype(np.float32)
    freqs = np.fft.rfftfreq(frame, 1.0 / sr)
    inband = (freqs >= band[0]) & (freqs <= band[1])
    band_db = np.empty(n, np.float32)
    ratio = np.empty(n, np.float32)
    zcr = np.empty(n, np.float32)
    BLK = 4000
    base = np.arange(frame)[None, :]
    for s in range(0, n, BLK):
        e = min(n, s + BLK)
        fr = mono[base + hop * np.arange(s, e)[:, None]]
        spec = np.abs(np.fft.rfft(fr * win, axis=1)) ** 2
        be = spec[:, inband].sum(1)
        te = spec.sum(1) + 1e-12
        band_db[s:e] = 10 * np.log10(be + 1e-12)
        ratio[s:e] = be / te
        zcr[s:e] = np.mean(np.abs(np.diff(np.signbit(fr).astype(np.int8), axis=1)), axis=1)

    floor = np.percentile(band_db, 15)
    peak = np.percentile(band_db, 99)
    thr = max(floor + thr_db, peak - 50)           # relative to noise floor, never below -50 dB of peak
    voiced = (band_db > thr) & (ratio > 0.45) & (zcr < 0.5)

    def runs(mask, val):
        m = np.concatenate([[not val], mask == val, [not val]]).astype(np.int8)
        d = np.diff(m)
        return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))

    for a, b in runs(voiced, False):                # fill gaps < 150 ms between syllables
        if 0 < a and b < n and (b - a) < 15:
            voiced[a:b] = True
    for a, b in runs(voiced, True):                 # drop clicks < 60 ms
        if (b - a) < 6:
            voiced[a:b] = False
    out = voiced.copy()                             # pre-roll 50 ms, hangover 200 ms
    for a, b in runs(voiced, True):
        out[max(0, a - 5):min(n, b + 20)] = True
    return out, hop


def voice_gate(x: np.ndarray, sr: int, thr_db: float = 10.0,
               mode: str = "mute", duck_db: float = -35.0) -> tuple[np.ndarray, float]:
    """Apply the gate to (samples, channels) float audio. Returns (audio, fraction_gated)."""
    mono = x.mean(axis=1)
    mask, hop = voice_mask(mono, sr, thr_db)
    if mask.size == 0:
        return x, 0.0
    g = 0.0 if mode == "mute" else 10 ** (duck_db / 20)
    frame_gain = np.where(mask, g, 1.0).astype(np.float32)
    offset = int(0.015 * sr)                        # frame centre
    gain = np.ones(len(mono), np.float32)
    seg = np.repeat(frame_gain, hop)
    gain[offset:offset + len(seg)] = seg[:max(0, len(mono) - offset)]
    ramp = max(1, int(0.010 * sr))                  # 10 ms fades, no clicks
    gain = np.convolve(gain, np.ones(ramp, np.float32) / ramp, mode="same")
    return x * gain[:, None], float(mask.mean())


# ---------------------------------------------------------------------------
# VAULT: public-key encryption of originals
# ---------------------------------------------------------------------------
MAGIC = b"SCRBVLT1"
CHUNK = 1 << 20


def keygen(keydir: str):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    os.makedirs(keydir, exist_ok=True)
    pub_p = os.path.join(keydir, "vault_public.pem")
    prv_p = os.path.join(keydir, "vault_private.pem")
    if os.path.exists(prv_p) or os.path.exists(pub_p):
        sys.exit(f"Keys already exist in {keydir}. Move them first; overwriting would orphan your vault.")
    pw = getpass.getpass("Passphrase for the PRIVATE key (blank = none): ")
    if pw and getpass.getpass("Repeat passphrase: ") != pw:
        sys.exit("Passphrases differ.")
    key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    enc = serialization.BestAvailableEncryption(pw.encode()) if pw else serialization.NoEncryption()
    with open(prv_p, "wb") as f:
        f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, enc))
    with open(pub_p, "wb") as f:
        f.write(key.public_key().public_bytes(serialization.Encoding.PEM,
                                              serialization.PublicFormat.SubjectPublicKeyInfo))
    print(f"Wrote {pub_p}  (stays on the Scrubber)")
    print(f"Wrote {prv_p}  (MOVE THIS to the restore-node USB stick, then delete it here)")


def _load_public(path):
    from cryptography.hazmat.primitives import serialization
    if not os.path.exists(path):
        sys.exit(f"No public key at {path}. Run:  python scrubber.py keygen")
    with open(path, "rb") as f:
        return serialization.load_pem_public_key(f.read())


def _oaep():
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    return padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None)


def vault_encrypt(src, name: str, out_path: str, pubkey):
    """src: path or binary file object. Chunked AES-256-GCM, key wrapped with RSA-OAEP."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    dkey = AESGCM.generate_key(bit_length=256)
    aes = AESGCM(dkey)
    wrapped = pubkey.encrypt(dkey, _oaep())
    fid = secrets.token_bytes(16)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fin = open(src, "rb") if isinstance(src, str) else src
    tmp = out_path + ".part"
    with open(tmp, "wb") as fo:
        fo.write(MAGIC + struct.pack(">H", len(wrapped)) + wrapped + fid)
        chunks = [json.dumps({"name": name, "t": time.time()}).encode()]
        idx = 0
        nxt = fin.read(CHUNK)
        while True:
            if chunks:
                cur = chunks.pop()
            else:
                cur, nxt = nxt, fin.read(CHUNK)
            final = (not chunks) and (nxt == b"") and idx > 0
            nonce = secrets.token_bytes(12)
            ct = aes.encrypt(nonce, cur, fid + struct.pack(">QB", idx, final))
            fo.write(struct.pack(">IB", len(ct), final) + nonce + ct)
            idx += 1
            if final:
                break
    if isinstance(src, str):
        fin.close()
    os.replace(tmp, out_path)


def vault_decrypt(path: str, out_dir: str, prvkey) -> str:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            raise ValueError("not a Scrubber vault file")
        (wl,) = struct.unpack(">H", f.read(2))
        aes = AESGCM(prvkey.decrypt(f.read(wl), _oaep()))
        fid = f.read(16)
        idx, meta, fo, out_path = 0, None, None, None
        while True:
            hdr = f.read(5)
            if len(hdr) < 5:
                raise ValueError("vault file truncated (missing final chunk)")
            ln, final = struct.unpack(">IB", hdr)
            nonce = f.read(12)
            pt = aes.decrypt(nonce, f.read(ln), fid + struct.pack(">QB", idx, final))
            if idx == 0:
                meta = json.loads(pt)
                out_path = os.path.join(out_dir, os.path.basename(meta["name"]))
                os.makedirs(out_dir, exist_ok=True)
                fo = open(out_path + ".part", "wb")
            else:
                fo.write(pt)
            idx += 1
            if final:
                break
        fo.close()
        os.replace(out_path + ".part", out_path)
        return out_path


# ---------------------------------------------------------------------------
# FILE MODE
# ---------------------------------------------------------------------------
def scrub_image(src, dst, finder, mode="blur"):
    img = cv2.imread(src, cv2.IMREAD_COLOR)        # applies EXIF rotation, drops EXIF
    if img is None:
        raise ValueError("unreadable image")
    boxes = finder.find(img)
    out = blur_faces(img, boxes, mode=mode)
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if dst.lower().endswith((".jpg", ".jpeg")) else []
    if not cv2.imwrite(dst, out, params):
        raise ValueError("write failed")
    return {"faces": len(boxes)}


def scrub_audio(src, dst, thr_db, amode):
    ok, sr, ch = probe_audio(src)
    if not ok:
        raise ValueError("no audio stream")
    x = decode_audio(src, sr, ch)
    y, frac = voice_gate(x, sr, thr_db, amode)
    encode_audio(y, sr, dst)
    return {"voice_pct": round(100 * frac, 1), "seconds": round(len(x) / sr, 1)}


def scrub_video(src, dst, finder, thr_db, amode, mode="blur", hold=8, progress=True):
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise ValueError("unreadable video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not (1 < fps < 241):
        fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ok, frame = cap.read()
    if not ok:
        raise ValueError("no frames")
    H, W = frame.shape[:2]
    W2, H2 = W - W % 2, H - H % 2                   # yuv420p needs even dims

    has_a, sr, ch = probe_audio(src)
    stats = {"frames": 0, "face_frames": 0, "voice_pct": None}
    with tempfile.TemporaryDirectory() as td:
        cmd = [ffmpeg_exe(), "-v", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W2}x{H2}", "-r", f"{fps:.3f}", "-i", "pipe:0"]
        if has_a:
            x = decode_audio(src, sr, ch)
            y, frac = voice_gate(x, sr, thr_db, amode)
            stats["voice_pct"] = round(100 * frac, 1)
            apath = os.path.join(td, "a.f32")
            np.ascontiguousarray(y, np.float32).tofile(apath)
            cmd += ["-f", "f32le", "-ar", str(sr), "-ac", str(ch), "-i", apath,
                    "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "160k", "-shortest"]
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-map_metadata", "-1", "-movflags", "+faststart", dst]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        holder = BoxHold(hold)
        t0 = time.time()
        while ok:
            boxes = holder.update(finder.find(frame))
            stats["frames"] += 1
            stats["face_frames"] += bool(boxes)
            proc.stdin.write(blur_faces(frame, boxes, mode=mode)[:H2, :W2].tobytes())
            if progress and stats["frames"] % 30 == 0:
                rate = stats["frames"] / (time.time() - t0)
                sys.stdout.write(f"\r    frame {stats['frames']}/{total or '?'}  {rate:.1f} fps")
                sys.stdout.flush()
            ok, frame = cap.read()
        cap.release()
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg encode failed")
    if progress:
        print()
    return stats


def iter_files(root, skip_dirs):
    if os.path.isfile(root):
        yield root, os.path.basename(root)
        return
    skip = {os.path.abspath(d) for d in skip_dirs}
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if os.path.abspath(os.path.join(dp, d)) not in skip and not d.startswith(".")]
        for fn in sorted(fns):
            if not fn.startswith("."):
                p = os.path.join(dp, fn)
                yield p, os.path.relpath(p, root)


def cmd_file(a):
    finder = FaceFinder(a.detector)                                   # stills: thorough
    vfinder = FaceFinder(a.detector, det_max_side=720, scale_factor=1.15, fast=True)  # video: faster
    pub = None if a.no_vault else _load_public(a.pubkey)
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for src, rel in iter_files(a.input, [a.out, a.vault]):
        ext = os.path.splitext(src)[1].lower()
        stem = os.path.splitext(rel)[0]
        if ext in IMAGE_EXT:
            kind, dst = "image", os.path.join(a.out, rel)
        elif ext in VIDEO_EXT:
            kind, dst = "video", os.path.join(a.out, stem + ".mp4")
        elif ext in AUDIO_EXT:
            kind, dst = "audio", os.path.join(a.out, stem + (ext if ext in (".wav", ".flac") else ".mp3"))
        else:
            print(f"  skip  {rel}  (unsupported type)")
            continue
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        t0 = time.time()
        print(f"  {kind:5s} {rel}")
        try:
            if kind == "image":
                st = scrub_image(src, dst, finder, a.mode)
            elif kind == "audio":
                st = scrub_audio(src, dst, a.vad_db, a.audio_mode)
            else:
                st = scrub_video(src, dst, vfinder, a.vad_db, a.audio_mode, a.mode, a.hold)
            if pub is not None:
                vault_encrypt(src, rel, os.path.join(a.vault, rel + ".vault"), pub)
            st.update(file=rel, kind=kind, out=os.path.relpath(dst, a.out),
                      secs=round(time.time() - t0, 2), status="ok")
            print(f"        -> {st}")
        except Exception as e:  # keep going through the rest of the drive
            st = dict(file=rel, kind=kind, status=f"error: {e}")
            print(f"        !! {e}")
        rows.append(st)
    if rows:
        keys = ["file", "kind", "status", "out", "faces", "frames", "face_frames", "voice_pct", "seconds", "secs"]
        with open(os.path.join(a.out, "scrub_log.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    print(f"\nDone: {len(rows)} files. Scrubbed -> {a.out}" +
          ("" if a.no_vault else f"   Encrypted originals -> {a.vault}"))
    if not a.no_vault:
        print("Originals were NOT deleted. Delete them yourself once you have checked the vault restores.")


# ---------------------------------------------------------------------------
# LIVE MODE
# ---------------------------------------------------------------------------
def cmd_live(a):
    src = int(a.source) if str(a.source).isdigit() else a.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera/source {a.source}. Try --source 1, or check OS camera permission.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    finder = FaceFinder(a.detector, det_max_side=a.det_side, scale_factor=1.2, fast=True)
    holder = BoxHold(a.hold)
    pub = _load_public(a.pubkey) if a.keep_raw else None
    os.makedirs(a.out, exist_ok=True)
    show_raw, rec, raw_tmp, n, t_last, fps = False, None, None, 0, time.time(), 0.0
    win = "SCRUBBER (q quit | b before/after | s snapshot | r record)"
    if not a.headless:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def stamp():
        return time.strftime("%Y%m%d_%H%M%S")

    def open_writer(path, w, h, fps_):
        return subprocess.Popen([ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                 "-s", f"{w}x{h}", "-r", str(fps_), "-i", "pipe:0", "-c:v", "libx264",
                                 "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", path],
                                stdin=subprocess.PIPE)

    def stop_rec():
        nonlocal rec, raw_tmp
        if rec:
            rec[0].stdin.close(); rec[0].wait()
            print(f"  saved {rec[1]}")
        if raw_tmp:
            raw_tmp[0].stdin.close(); raw_tmp[0].wait()
            vault_encrypt(raw_tmp[1], os.path.basename(raw_tmp[1]),
                          os.path.join(a.vault, os.path.basename(raw_tmp[1]) + ".vault"), pub)
            os.remove(raw_tmp[1])                   # plaintext existed on disk only while recording
            print(f"  raw recording encrypted to {a.vault}")
        rec, raw_tmp = None, None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        boxes = holder.update(finder.find(frame))
        clean = blur_faces(frame, boxes, mode=a.mode)
        n += 1
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(1e-6, now - t_last)
        t_last = now
        H, W = clean.shape[:2]
        if rec:
            rec[0].stdin.write(clean[:H - H % 2, :W - W % 2].tobytes())
        if raw_tmp:
            raw_tmp[0].stdin.write(frame[:H - H % 2, :W - W % 2].tobytes())

        if not a.headless:
            view = (frame if show_raw else clean).copy()
            cv2.rectangle(view, (0, 0), (W, 34), (0, 0, 0), -1)
            label = "RAW (preview only, never saved)" if show_raw else "SCRUBBED"
            col = (0, 0, 255) if show_raw else (0, 220, 0)
            cv2.putText(view, f"SCRUBBER // OFFLINE // {label} // faces {len(boxes)} // {fps:4.1f} fps"
                        + ("  // REC" if rec else ""), (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
            cv2.imshow(win, view)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("b"):
                show_raw = not show_raw
            if k == ord("s"):
                p = os.path.join(a.out, f"snap_{stamp()}.jpg")
                cv2.imwrite(p, clean, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if pub:
                    okj, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    vault_encrypt(io.BytesIO(buf.tobytes()), os.path.basename(p),
                                  os.path.join(a.vault, os.path.basename(p) + ".vault"), pub)
                print(f"  snapshot {p}")
            if k == ord("r"):
                if rec:
                    stop_rec()
                else:
                    p = os.path.join(a.out, f"live_{stamp()}.mp4")
                    rec = (open_writer(p, W - W % 2, H - H % 2, 15), p)
                    if pub:
                        rp = os.path.join(tempfile.gettempdir(), f"raw_{stamp()}.mp4")
                        raw_tmp = (open_writer(rp, W - W % 2, H - H % 2, 15), rp)
                    print("  recording... (r to stop)")
        elif a.max_frames and n >= a.max_frames:
            break
        if a.headless and n % 30 == 0:
            print(f"  frames {n}  faces {len(boxes)}  {fps:.1f} fps")
    stop_rec()
    cap.release()
    if not a.headless:
        cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# RESTORE NODE
# ---------------------------------------------------------------------------
def cmd_restore(a):
    from cryptography.hazmat.primitives import serialization
    with open(a.key, "rb") as f:
        data = f.read()
    try:
        prv = serialization.load_pem_private_key(data, password=None)
    except TypeError:
        prv = serialization.load_pem_private_key(data, password=getpass.getpass("Private key passphrase: ").encode())
    paths = [a.input] if os.path.isfile(a.input) else [
        os.path.join(dp, f) for dp, _, fs in os.walk(a.input) for f in fs if f.endswith(".vault")]
    for p in sorted(paths):
        rel_dir = os.path.dirname(os.path.relpath(p, a.input)) if os.path.isdir(a.input) else ""
        try:
            print("  restored", vault_decrypt(p, os.path.join(a.out, rel_dir), prv))
        except Exception as e:
            print(f"  !! {p}: {e}")


def main():
    ap = argparse.ArgumentParser(description="The Scrubber: offline face blur + voice gate + encrypted vault")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--detector", choices=["haar", "dnn"], default="haar",
                       help="haar = Tier 0 AI-free (default). dnn = SCRFD model (run get_models.py)")
        p.add_argument("--mode", choices=["blur", "pixelate"], default="blur")
        p.add_argument("--hold", type=int, default=8, help="video: keep a face box N frames after it is lost")
        p.add_argument("--pubkey", default=os.path.join(DEFAULT_KEYS, "vault_public.pem"))
        p.add_argument("--vault", default="vault")

    k = sub.add_parser("keygen", help="create the vault key pair")
    k.add_argument("--keys", default=DEFAULT_KEYS)

    f = sub.add_parser("file", help="batch-scrub a file, folder, or USB drive")
    f.add_argument("input")
    f.add_argument("-o", "--out", default="scrubbed")
    f.add_argument("--vad-db", type=float, default=10.0, help="voice gate: dB above noise floor (lower = mutes more)")
    f.add_argument("--audio-mode", choices=["mute", "duck"], default="mute")
    f.add_argument("--no-vault", action="store_true", help="do not keep encrypted originals")
    common(f)

    lv = sub.add_parser("live", help="real-time webcam scrub with preview window")
    lv.add_argument("--source", default="0", help="camera index (0,1,...) or a video file path")
    lv.add_argument("--width", type=int, default=1280)
    lv.add_argument("--height", type=int, default=720)
    lv.add_argument("--det-side", type=int, default=480, help="downscale for detection speed")
    lv.add_argument("-o", "--out", default="scrubbed")
    lv.add_argument("--keep-raw", action="store_true", help="also save raw snapshots/recordings, encrypted")
    lv.add_argument("--headless", action="store_true", help="no window (Pi without screen / testing)")
    lv.add_argument("--max-frames", type=int, default=0)
    common(lv)
    lv.set_defaults(hold=5)

    r = sub.add_parser("restore", help="restore node: decrypt vault files with the private key")
    r.add_argument("input", help="a .vault file or a vault folder")
    r.add_argument("-o", "--out", default="restored")
    r.add_argument("--key", default=os.path.join(DEFAULT_KEYS, "vault_private.pem"))

    a = ap.parse_args()
    {"keygen": lambda: keygen(a.keys), "file": lambda: cmd_file(a),
     "live": lambda: cmd_live(a), "restore": lambda: cmd_restore(a)}[a.cmd]()


if __name__ == "__main__":
    main()
