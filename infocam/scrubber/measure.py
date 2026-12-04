#!/usr/bin/env python3
"""
measure.py - plausibility / efficacy harness for the Scrubber.

"Working" = measured baseline -> apply -> measure against a real tool.
The real tool here is the adversary in adversary.py:
    SCRFD-500M detector + ArcFace (w600k MobileFaceNet) recognizer, offline.

IMAGES  (python measure.py images <folder-of-YOUR-photos> [--gallery <more-photos-of-you>])
  For every photo it runs three conditions through the adversary:
    control    : the untouched original                 (proves the adversary works)
    haar_blur  : what the Scrubber (Tier 0) outputs      (the thing we are grading)
    ideal_blur : blur placed on the ADVERSARY's own boxes (ceiling: "if detection were perfect")
  ...at each JPEG quality (lossless, 90, 70, 50, 30) to test survival through re-encoding.
  It reports:
    * Haar recall   : of the faces SCRFD finds in the original, how many Haar also found
    * detect rate   : faces SCRFD still finds after scrubbing
    * match (open)  : faces SCRFD finds AND ArcFace links back to the identity
    * match (forced): attacker knows where the face was, aligns there anyway, ArcFace links it
  Identity reference = the face in the original photo (can they link the scrubbed copy back
  to the original?) or, with --gallery, the mean embedding of separate photos of you
  (can they recognise you at all?).

VIDEO  (python measure.py video original.mp4 scrubbed.mp4 [--every 10])
  Same metrics on sampled frame pairs. The scrubbed video has already been through H.264.

AUDIO  (python measure.py audio original.mp3 scrubbed.mp3 --vosk-model <dir>)
  Adversary = Vosk offline speech recognizer. Words recognised before vs after, and after
  an extra MP3 64 kbps re-encode. Without --vosk-model it only reports the gated fraction.

Outputs go to --report (default: report/): results CSV, summary.json, chart PNG.
No numbers are invented: every figure printed comes from a run on your files.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

from adversary import SCRFD, ArcFace, iou
import scrubber as S

QUALITIES = [None, 90, 70, 50, 30]          # None = lossless (PNG)
COND = ["control", "haar_blur", "ideal_blur"]


def jpeg(img, q):
    if q is None:
        return img
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def haar_hit(ref_box, haar_boxes):
    cx, cy = (ref_box[0] + ref_box[2]) / 2, (ref_box[1] + ref_box[3]) / 2
    return any(iou(ref_box, np.array(b, float)) > 0.25 or
               (b[0] <= cx <= b[2] and b[1] <= cy <= b[3]) for b in haar_boxes)


def grade(img, refs, ref_embs, det, rec, thr):
    """Run the adversary on img; for each reference face return (detected, open_sim, forced_sim)."""
    dets = det.detect(img)
    out = []
    for r, e in zip(refs, ref_embs):
        best = max(dets, key=lambda d: iou(r.box, d.box), default=None)
        detected = best is not None and iou(r.box, best.box) > 0.3
        open_sim = float(rec.embed(img, best.kps) @ e) if detected else None
        forced_sim = float(rec.embed(img, r.kps) @ e)
        out.append((detected, open_sim, forced_sim))
    return out


def eval_pair(orig, scrubbed_by_cond, det, rec, gallery, thr, tag, rows):
    """orig: original frame. scrubbed_by_cond: {cond: image or callable(haar boxes)}."""
    refs = det.detect(orig)
    if not refs:
        return 0, 0
    ref_embs = [gallery if gallery is not None else rec.embed(orig, r.kps) for r in refs]
    for cond, img in scrubbed_by_cond.items():
        for q in (QUALITIES if cond != "video" else [None]):
            for fi, (d, osim, fsim) in enumerate(grade(jpeg(img, q), refs, ref_embs, det, rec, thr)):
                rows.append(dict(item=tag, face=fi, face_px=int(refs[fi].box[2] - refs[fi].box[0]),
                                 cond=cond, jpeg=q or "lossless", detected=int(d),
                                 open_sim=None if osim is None else round(osim, 4),
                                 forced_sim=round(fsim, 4),
                                 open_match=int(osim is not None and osim > thr),
                                 forced_match=int(fsim > thr)))
    return len(refs), refs


def summarize(rows, conds, quals):
    summ = {}
    for c in conds:
        for q in quals:
            rs = [r for r in rows if r["cond"] == c and str(r["jpeg"]) == str(q)]
            if not rs:
                continue
            n = len(rs)
            summ[f"{c}|{q}"] = dict(
                n_faces=n,
                detect_rate=round(sum(r["detected"] for r in rs) / n, 3),
                open_match_rate=round(sum(r["open_match"] for r in rs) / n, 3),
                forced_match_rate=round(sum(r["forced_match"] for r in rs) / n, 3),
                mean_forced_sim=round(float(np.mean([r["forced_sim"] for r in rs])), 3))
    return summ


def print_table(summ):
    print(f"\n{'condition':12s} {'jpeg':>8s} {'faces':>6s} {'detect':>7s} {'match':>7s} {'forced':>7s} {'sim':>6s}")
    for k, v in summ.items():
        c, q = k.split("|")
        print(f"{c:12s} {q:>8s} {v['n_faces']:6d} {v['detect_rate']:7.0%} {v['open_match_rate']:7.0%} "
              f"{v['forced_match_rate']:7.0%} {v['mean_forced_sim']:6.2f}")


def chart(summ, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"control": "#2a78d6", "haar_blur": "#eb6834", "ideal_blur": "#1baf7a"}
    names = {"control": "Original (control)", "haar_blur": "Scrubber Tier 0 (Haar)",
             "ideal_blur": "Blur on adversary's boxes (ceiling)"}
    quals = ["lossless", "90", "70", "50", "30"]
    conds = [c for c in COND if any(k.startswith(c + "|") for k in summ)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), facecolor="#fcfcfb")
    for ax, metric, lab in zip(axes, ["detect_rate", "forced_match_rate"],
                               ["Faces the adversary still DETECTS", "Faces the adversary still IDENTIFIES (forced align)"]):
        ax.set_facecolor("#fcfcfb")
        w = 0.8 / len(conds)
        for i, c in enumerate(conds):
            vals = [summ.get(f"{c}|{q}", {}).get(metric, np.nan) * 100 for q in quals]
            xs = np.arange(len(quals)) + (i - (len(conds) - 1) / 2) * w
            ax.bar(xs, vals, w - 0.03, color=colors[c], label=names[c])
            for x, v in zip(xs, vals):
                if not np.isnan(v):
                    ax.text(x, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color="#52514e")
        ax.set_xticks(range(len(quals)), [q if q == "lossless" else f"JPEG q{q}" for q in quals])
        ax.set_ylim(0, 110)
        ax.set_ylabel("% of reference faces", color="#52514e")
        ax.set_title(lab, fontsize=10, color="#0b0b0b", loc="left")
        ax.grid(axis="y", color="#e6e5e0", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors="#52514e", labelsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=len(conds))
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color="#0b0b0b")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def load_gallery(folder, det, rec):
    embs = []
    for fn in sorted(os.listdir(folder)):
        img = cv2.imread(os.path.join(folder, fn))
        if img is None:
            continue
        fs = det.detect(img)
        if fs:
            biggest = max(fs, key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]))
            embs.append(rec.embed(img, biggest.kps))
    if not embs:
        sys.exit("No faces found in gallery folder.")
    g = np.mean(embs, 0)
    print(f"Gallery: {len(embs)} reference photos")
    return g / np.linalg.norm(g)


def cmd_images(a):
    det, rec = SCRFD(), ArcFace()
    haar = S.FaceFinder("haar")
    gallery = load_gallery(a.gallery, det, rec) if a.gallery else None
    os.makedirs(a.report, exist_ok=True)
    rows, recall_rows = [], []
    files = [f for f in sorted(os.listdir(a.folder)) if os.path.splitext(f)[1].lower() in S.IMAGE_EXT]
    for fn in files:
        img = cv2.imread(os.path.join(a.folder, fn))
        if img is None:
            continue
        hb = haar.find(img)
        refs = det.detect(img)
        conds = {"control": img, "haar_blur": S.blur_faces(img, hb),
                 "ideal_blur": S.blur_faces(img, [tuple(int(v) for v in r.box) for r in refs])}
        eval_pair(img, conds, det, rec, gallery, a.thr, fn, rows)
        hits = sum(haar_hit(r.box, hb) for r in refs)
        fps = sum(not any(iou(np.array(b, float), r.box) > 0.1 for r in refs) for b in hb)
        recall_rows.append(dict(item=fn, adversary_faces=len(refs), haar_boxes=len(hb), haar_hits=hits,
                                haar_false_pos=fps))
        print(f"  {fn}: adversary sees {len(refs)} faces, Haar found {hits} of them (+{fps} false boxes)")
    finish(a, rows, recall_rows, "images")


def cmd_video(a):
    det, rec = SCRFD(), ArcFace()
    gallery = load_gallery(a.gallery, det, rec) if a.gallery else None
    c1, c2 = cv2.VideoCapture(a.original), cv2.VideoCapture(a.scrubbed)
    rows, i = [], 0
    while True:
        ok1, f1 = c1.read()
        ok2, f2 = c2.read()
        if not (ok1 and ok2):
            break
        if i % a.every == 0:
            if f2.shape != f1.shape:
                f2 = cv2.resize(f2, (f1.shape[1], f1.shape[0]))
            eval_pair(f1, {"control": f1, "haar_blur": f2}, det, rec, gallery, a.thr, f"frame{i}", rows)
        i += 1
    print(f"  sampled {len(set(r['item'] for r in rows))} frames with faces out of {i}")
    finish(a, rows, [], "video")


def finish(a, rows, recall_rows, kind):
    if not rows:
        sys.exit("The adversary found no faces in the input, nothing to measure.")
    os.makedirs(a.report, exist_ok=True)
    with open(os.path.join(a.report, f"{kind}_faces.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    summ = summarize(rows, COND, ["lossless", 90, 70, 50, 30])
    out = {"threshold": a.thr, "identity_reference": "gallery" if a.gallery else "original photo",
           "summary": summ}
    if recall_rows:
        with open(os.path.join(a.report, "haar_vs_adversary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(recall_rows[0].keys()))
            w.writeheader(); w.writerows(recall_rows)
        tot = sum(r["adversary_faces"] for r in recall_rows)
        hit = sum(r["haar_hits"] for r in recall_rows)
        fp = sum(r["haar_false_pos"] for r in recall_rows)
        out["haar_recall_vs_adversary"] = round(hit / tot, 3) if tot else None
        out["haar_missed_faces"] = tot - hit
        out["haar_false_boxes"] = fp
        print(f"\nHaar recall vs SCRFD: {hit}/{tot} faces ({hit / tot:.0%}); missed {tot - hit}; false boxes {fp}")
    print_table(summ)
    with open(os.path.join(a.report, f"{kind}_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    chart(summ, os.path.join(a.report, f"{kind}_chart.png"),
          f"Scrubber vs SCRFD + ArcFace ({kind}, {len(rows) // max(1, len(set((r['cond'], str(r['jpeg'])) for r in rows)))} faces, "
          f"match threshold {a.thr})")
    print(f"\nReport written to {a.report}/")


def cmd_audio(a):
    ok, sr, ch = S.probe_audio(a.original)
    x = S.decode_audio(a.original, sr, ch)
    m, _ = S.voice_mask(x.mean(1), sr, a.vad_db)
    res = {"seconds": round(len(x) / sr, 1), "fraction_gated": round(float(m.mean()), 3)}
    print(f"  voice gate marks {m.mean():.0%} of {len(x) / sr:.1f} s as speech")
    if a.vosk_model:
        try:
            from vosk import Model, KaldiRecognizer, SetLogLevel
        except ImportError:
            sys.exit("pip install vosk   (and download a model from alphacephei.com/vosk/models)")
        SetLogLevel(-1)
        model = Model(a.vosk_model)

        def words(path):
            pcm = subprocess.run([S.ffmpeg_exe(), "-v", "error", "-i", path, "-ac", "1", "-ar", "16000",
                                  "-f", "s16le", "pipe:1"], capture_output=True, check=True).stdout
            r = KaldiRecognizer(model, 16000)
            r.SetWords(True)
            txt = []
            for i in range(0, len(pcm), 8000):
                if r.AcceptWaveform(pcm[i:i + 8000]):
                    txt.append(json.loads(r.Result()).get("text", ""))
            txt.append(json.loads(r.FinalResult()).get("text", ""))
            return " ".join(t for t in txt if t).split()

        with tempfile.TemporaryDirectory() as td:
            re64 = os.path.join(td, "re.mp3")
            subprocess.run([S.ffmpeg_exe(), "-v", "error", "-y", "-i", a.scrubbed, "-b:a", "64k", re64], check=True)
            w0, w1, w2 = words(a.original), words(a.scrubbed), words(re64)
        res.update(asr_words_original=len(w0), asr_words_scrubbed=len(w1), asr_words_scrubbed_mp3_64k=len(w2),
                   transcript_original=" ".join(w0), transcript_scrubbed=" ".join(w1))
        print(f"  ASR words: original {len(w0)}  scrubbed {len(w1)}  scrubbed+MP3 64k {len(w2)}")
        print(f"  original : {' '.join(w0)[:200]}")
        print(f"  scrubbed : {' '.join(w1)[:200]}")
    else:
        print("  (no --vosk-model given: ASR adversary skipped)")
    os.makedirs(a.report, exist_ok=True)
    with open(os.path.join(a.report, "audio_summary.json"), "w") as f:
        json.dump(res, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description="Measure the Scrubber against an open face/speech adversary")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("images"); i.add_argument("folder")
    v = sub.add_parser("video"); v.add_argument("original"); v.add_argument("scrubbed")
    v.add_argument("--every", type=int, default=10)
    au = sub.add_parser("audio"); au.add_argument("original"); au.add_argument("scrubbed")
    au.add_argument("--vosk-model"); au.add_argument("--vad-db", type=float, default=10.0)
    for p in (i, v, au):
        p.add_argument("--report", default="report")
    for p in (i, v):
        p.add_argument("--gallery", help="folder of OTHER photos of the same person (you)")
        p.add_argument("--thr", type=float, default=0.35, help="ArcFace cosine match threshold")
    a = ap.parse_args()
    {"images": cmd_images, "video": cmd_video, "audio": cmd_audio}[a.cmd](a)


if __name__ == "__main__":
    main()
