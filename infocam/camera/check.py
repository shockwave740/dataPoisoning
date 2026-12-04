#!/usr/bin/env python3
"""
check.py - the one proof check for INFOCAM. Run it on a laptop after
`infocam.py process` (it reads out/process_log.json to pair originals with outputs).

The judge is deliberately NOT the camera's own detector:
  camera uses : SCRFD-500M (+ Haar)          tiny, Pi-friendly
  judge uses  : SCRFD-10G + ArcFace-R50      ~7x bigger detector, bigger recognizer (InsightFace buffalo_l)

For every face the judge finds in the ORIGINAL, it asks of the PROTECTED file
(lossless, and after JPEG re-encode at q75 and q40, the way platforms recompress):
  detected   : does the judge still find a face there?            (presence leak)
  identified : aligned where the face was, does ArcFace still match
               the original face (cosine > 0.35)?                 (identity leak)
And for every file: what metadata survives (GPS, time, device)?
Audio (optional): words recognised by Vosk before vs after the voice gate.

    python check.py --fetch                  # one time: download judge models (~280 MB zip, keeps 190 MB)
    python check.py                          # uses out/process_log.json
    python check.py --vosk vosk-model-small-en-us-0.15
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
import zipfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scrubber"))
import adversary as A  # noqa: E402
import scrubber as S   # noqa: E402

JUDGE_DIR = os.environ.get("INFOCAM_JUDGE_DIR", os.path.join(HERE, "judge"))
JUDGE_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
JUDGE_FILES = ["det_10g.onnx", "w600k_r50.onnx"]
QUALS = [None, 75, 40]
MATCH = 0.35


def fetch():
    os.makedirs(JUDGE_DIR, exist_ok=True)
    z = os.path.join(JUDGE_DIR, "buffalo_l.zip")
    print("downloading", JUDGE_URL)
    urllib.request.urlretrieve(JUDGE_URL, z)
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            if os.path.basename(n) in JUDGE_FILES:
                with zf.open(n) as s, open(os.path.join(JUDGE_DIR, os.path.basename(n)), "wb") as d:
                    d.write(s.read())
    os.remove(z)


def jpeg(img, q):
    if q is None:
        return img
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


def read_meta(path):
    """What an uploader/scraper would see. EXIF for images, container tags for A/V."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg", ".tif", ".tiff", ".webp"):
        import piexif
        try:
            ex = piexif.load(path)
        except Exception:
            return {}
        out = {}
        z, e, g = ex.get("0th", {}), ex.get("Exif", {}), ex.get("GPS", {})
        for k, tag in (("make", piexif.ImageIFD.Make), ("model", piexif.ImageIFD.Model)):
            if tag in z:
                out[k] = z[tag].decode(errors="replace") if isinstance(z[tag], bytes) else z[tag]
        if piexif.ExifIFD.DateTimeOriginal in e:
            out["time"] = e[piexif.ExifIFD.DateTimeOriginal].decode()
        if piexif.GPSIFD.GPSLatitude in g:
            def dec(v, ref):
                d = v[0][0] / v[0][1] + v[1][0] / v[1][1] / 60 + v[2][0] / v[2][1] / 3600
                return round(-d if ref in (b"S", b"W") else d, 5)
            out["gps"] = [dec(g[piexif.GPSIFD.GPSLatitude], g.get(piexif.GPSIFD.GPSLatitudeRef)),
                          dec(g[piexif.GPSIFD.GPSLongitude], g.get(piexif.GPSIFD.GPSLongitudeRef))]
        if "thumbnail" in ex and ex["thumbnail"]:
            out["thumbnail"] = True
        return out
    p = subprocess.run([S.ffmpeg_exe(), "-hide_banner", "-i", path], capture_output=True, text=True, errors="replace")
    tags = {}
    for line in p.stderr.splitlines():
        s = line.strip()
        if ":" in s and any(s.startswith(t) for t in ("creation_time", "location", "com.", "encoder", "title", "artist", "date", "comment")):
            k, v = s.split(":", 1)
            tags[k.strip()] = v.strip()
    return tags


class Judge:
    def __init__(self):
        if not all(os.path.exists(os.path.join(JUDGE_DIR, f)) for f in JUDGE_FILES):
            sys.exit("judge models missing: python check.py --fetch")
        self.det = A.SCRFD(os.path.join(JUDGE_DIR, "det_10g.onnx"), det_thresh=0.4)
        self.rec = A.ArcFace(os.path.join(JUDGE_DIR, "w600k_r50.onnx"))

    def grade(self, orig, prot):
        refs = self.det.detect(orig)
        res = []
        for q in QUALS:
            img = jpeg(prot, q)
            if img.shape[:2] != orig.shape[:2]:
                img = cv2.resize(img, (orig.shape[1], orig.shape[0]))
            found = self.det.detect(img)
            for i, r in enumerate(refs):
                ref_emb = self.rec.embed(orig, r.kps)
                hit = [f for f in found if A.iou(f.box, r.box) > 0.3]
                forced = float(ref_emb @ self.rec.embed(img, r.kps))      # attacker knows where the face was
                res.append({"q": q or "lossless", "face": i, "face_px": int(r.box[2] - r.box[0]),
                            "detected": bool(hit), "identified": forced > MATCH, "cos": round(forced, 3)})
        return len(refs), res


def frames(path, every=10):
    cap = cv2.VideoCapture(path)
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % every == 0:
            yield i, f
        i += 1
    cap.release()


def vosk_words(path, model_dir):
    from vosk import Model, KaldiRecognizer
    m = Model(model_dir)
    rec = KaldiRecognizer(m, 16000)
    pcm = subprocess.run([S.ffmpeg_exe(), "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", "16000",
                          "-f", "s16le", "pipe:1"], capture_output=True, check=True).stdout
    words = []
    for k in range(0, len(pcm), 8000):
        if rec.AcceptWaveform(pcm[k:k + 8000]):
            words += json.loads(rec.Result()).get("text", "").split()
    words += json.loads(rec.FinalResult()).get("text", "").split()
    return words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=os.path.join(HERE, "out", "process_log.json"))
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--vosk", help="path to an unzipped Vosk model folder")
    ap.add_argument("--video-every", type=int, default=10)
    ap.add_argument("-o", "--report", default=os.path.join(HERE, "report"))
    a = ap.parse_args()
    if a.fetch:
        return fetch()
    judge = Judge()
    os.makedirs(a.report, exist_ok=True)
    log = json.load(open(a.log))
    rows, files = [], []
    for item in log:
        if "error" in item:
            continue
        src, dst = item["source"], item["file"]
        ext = os.path.splitext(src)[1].lower()
        f = {"source": os.path.basename(src), "output": os.path.basename(dst),
             "meta_before": read_meta(src), "meta_after": read_meta(dst)}
        if ext in S.IMAGE_EXT:
            o, p = cv2.imread(src), cv2.imread(dst)
            n, res = judge.grade(o, p)
            for r in res:
                rows.append({"file": f["source"], "frame": 0, **r})
            f["faces_in_original"] = n
        elif ext in S.VIDEO_EXT:
            po = dict(frames(src, a.video_every)); pp = dict(frames(dst, a.video_every))
            n = 0
            for i in sorted(set(po) & set(pp)):
                k, res = judge.grade(po[i], pp[i]); n += k
                for r in res:
                    rows.append({"file": f["source"], "frame": i, **r})
            f["faces_in_original"] = n
        if a.vosk and (ext in S.AUDIO_EXT or ext in S.VIDEO_EXT):
            try:
                wb, wa = vosk_words(src, a.vosk), vosk_words(dst, a.vosk)
                f["asr_words_before"], f["asr_words_after"] = len(wb), len(wa)
                f["asr_after_text"] = " ".join(wa)[:200]
            except Exception as e:
                f["asr_error"] = str(e)
        files.append(f)

    summ = {}
    for q in ["lossless"] + [q for q in QUALS if q]:
        rq = [r for r in rows if r["q"] == q]
        if rq:
            summ[str(q)] = {"faces": len(rq),
                            "still_detected_pct": round(100 * np.mean([r["detected"] for r in rq]), 1),
                            "still_identified_pct": round(100 * np.mean([r["identified"] for r in rq]), 1),
                            "max_cos": max(r["cos"] for r in rq)}
    leaks = [f["source"] for f in files
             if f["meta_after"].get("gps") and f["meta_after"].get("gps") == f["meta_before"].get("gps")]
    out = {"faces": summ, "files": files, "real_gps_leaked_in": leaks}
    json.dump(out, open(os.path.join(a.report, "check_summary.json"), "w"), indent=2)
    with open(os.path.join(a.report, "check_faces.csv"), "w") as fh:
        if rows:
            fh.write(",".join(rows[0]) + "\n")
            for r in rows:
                fh.write(",".join(str(v) for v in r.values()) + "\n")

    print("\nFACES (judge = SCRFD-10G + ArcFace-R50, independent of the camera's detector)")
    print(f"{'condition':<10}{'faces':>7}{'detected':>11}{'identified':>12}{'max cos':>9}")
    for q, s in summ.items():
        print(f"{q:<10}{s['faces']:>7}{s['still_detected_pct']:>10}%{s['still_identified_pct']:>11}%{s['max_cos']:>9}")
    print("\nMETADATA")
    for f in files:
        print(f"  {f['source']:<28} before={json.dumps(f['meta_before'])}")
        print(f"  {'':<28} after ={json.dumps(f['meta_after'])}")
        if "asr_words_before" in f:
            print(f"  {'':<28} ASR words {f['asr_words_before']} -> {f['asr_words_after']}")
    print("\nreal GPS leaked in:", leaks or "none")
    print("report ->", a.report)


if __name__ == "__main__":
    main()
