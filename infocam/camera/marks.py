#!/usr/bin/env python3
"""
marks.py - two optional pixel stages for INFOCAM, plus a test that measures them.

  scribble(img, opacity)   random fake letters + scribbles over the whole image,
                           new pattern every call, blended at `opacity` (0.01-1.0).
                           Idea: a faint "typographic" layer a person can't see but
                           an AI reads wrong.  SEE THE MEASURED RESULT BEFORE USING IT.

  sign(img, tag) / verify(img)
                           an invisible ownership mark (DWT-DCT-SVD watermark from the open
                           invisible-watermark library that Stable Diffusion uses).
                           This is the photo version of signing your art: it proves
                           a copy came from you. It does not stop anyone using it.

    python marks.py test <image> [-o report_dir]     # OCR + watermark survival table
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import string
import subprocess
import sys

import cv2
import numpy as np

FONTS = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX,
         cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, cv2.FONT_HERSHEY_PLAIN]
DECOY_WORDS = ["stapler", "invoice", "receipt", "lamp", "toaster", "parking", "sample",
               "ocean", "garden", "bicycle", "warning", "kitchen", "radio", "pencil"]


def scribble_layer(h, w, rng):
    """White-on-black mask of random letters, decoy words, and pen scribbles."""
    m = np.zeros((h, w), np.uint8)
    s = max(h, w) / 1000
    for _ in range(int(60 * (h * w) / 1e6) + 20):
        if rng.random() < 0.5:
            txt = "".join(rng.choice(list(string.ascii_letters + string.digits), rng.integers(3, 9)))
        else:
            txt = rng.choice(DECOY_WORDS)
        org = (int(rng.integers(-50, w)), int(rng.integers(10, h + 30)))
        cv2.putText(m, txt, org, FONTS[rng.integers(len(FONTS))], float(rng.uniform(0.8, 2.6) * s),
                    255, int(rng.integers(1, 4)), cv2.LINE_AA)
    for _ in range(25):
        pts = np.cumsum(rng.normal(0, 25 * s, (int(rng.integers(5, 25)), 2)), 0) + [rng.integers(w), rng.integers(h)]
        cv2.polylines(m, [pts.astype(np.int32)], False, 255, int(rng.integers(1, 4)), cv2.LINE_AA)
    return m


def _glyph(rng, size):
    """A fake symbol: half of one random letter fused to the other half of another,
    plus a random stroke. Looks letter-like, is not any real character."""
    c = int(size * 1.6)
    halves = []
    for _ in range(2):
        g = np.zeros((c, c), np.uint8)
        ch = rng.choice(list(string.ascii_letters + string.digits + "&%$#@?"))
        font = FONTS[rng.integers(len(FONTS))]
        sc = size / 30
        (tw, th), _ = cv2.getTextSize(ch, font, sc, 2)
        cv2.putText(g, ch, ((c - tw) // 2, (c + th) // 2), font, sc, 255, int(rng.integers(1, 4)), cv2.LINE_AA)
        halves.append(g)
    out = halves[0].copy()
    cut = int(rng.integers(c // 3, 2 * c // 3))
    if rng.random() < 0.5:
        out[:, cut:] = halves[1][:, cut:]                 # left of A + right of B
    else:
        out[cut:, :] = halves[1][cut:, :]                 # top of A + bottom of B
    if rng.random() < 0.6:                                # extra stroke or hook
        p = rng.integers(0, c, (int(rng.integers(2, 4)), 2))
        cv2.polylines(out, [p.astype(np.int32)], False, 255, int(rng.integers(1, 3)), cv2.LINE_AA)
    M = cv2.getRotationMatrix2D((c / 2, c / 2), float(rng.uniform(0, 360)), float(rng.uniform(0.7, 1.3)))
    return cv2.warpAffine(out, M, (c, c))


def glyph_layer(h, w, rng):
    """Random fake symbols at random angles and sizes, plus random-angle scribbles."""
    m = np.zeros((h, w), np.uint8)
    base = max(h, w) / 40
    for _ in range(int(400 * (h * w) / 1e6) + 60):
        g = _glyph(rng, base * rng.uniform(0.5, 1.8))
        c = g.shape[0]
        x, y = int(rng.integers(-c // 2, w - c // 2)), int(rng.integers(-c // 2, h - c // 2))
        x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + c), min(h, y + c)
        if x1 > x0 and y1 > y0:
            m[y0:y1, x0:x1] = np.maximum(m[y0:y1, x0:x1], g[y0 - y:y1 - y, x0 - x:x1 - x])
    s = max(h, w) / 1000
    for _ in range(30):
        ang = rng.uniform(0, 2 * np.pi)
        steps = rng.normal(0, 18 * s, (int(rng.integers(6, 30)), 2)) + 22 * s * np.array([np.cos(ang), np.sin(ang)])
        pts = np.cumsum(steps, 0) + [rng.integers(w), rng.integers(h)]
        cv2.polylines(m, [pts.astype(np.int32)], False, 255, int(rng.integers(1, 4)), cv2.LINE_AA)
    return m


def scribble(img, opacity=0.03, seed=None, style="glyphs"):
    """style='glyphs' (fake half-letters at random angles, new every call) or 'words'.
    Dark-on-light or light-on-dark, whichever contrasts locally, at `opacity`."""
    rng = np.random.default_rng(seed if seed is not None else secrets.randbits(64))
    h, w = img.shape[:2]
    layer = glyph_layer if style == "glyphs" else scribble_layer
    m = layer(h, w, rng).astype(np.float32)[..., None] / 255
    lum = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 15).astype(np.float32)[..., None]
    ink = np.where(lum > 127, 0.0, 255.0)
    out = img.astype(np.float32) * (1 - opacity * m) + ink * (opacity * m)
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
def _wm():
    # imwatermark imports torch at load time only for its rivaGan method, which we never use.
    # Stub it so the kit doesn't need a 2+ GB torch install (install with: pip install --no-deps invisible-watermark).
    import importlib.util
    import types
    if "torch" not in sys.modules and importlib.util.find_spec("torch") is None:
        sys.modules.setdefault("torch", types.ModuleType("torch"))
    from imwatermark import WatermarkEncoder, WatermarkDecoder
    return WatermarkEncoder, WatermarkDecoder


def sign(img, tag: bytes):
    """tag: 4 bytes (your own random owner ID, keep it in the camera config)."""
    Enc, _ = _wm()
    e = Enc()
    e.set_watermark("bytes", tag)
    return e.encode(img, "dwtDctSvd")


def verify(img, tag: bytes) -> float:
    """Fraction of the 32 bits that match (1.0 = intact, ~0.5 = gone)."""
    _, Dec = _wm()
    got = Dec("bytes", 8 * len(tag)).decode(img, "dwtDctSvd")
    a = np.unpackbits(np.frombuffer(tag, np.uint8))
    b = np.unpackbits(np.frombuffer(bytes(got), np.uint8))
    return float((a == b).mean())


# ---------------------------------------------------------------------------
# TEST
# ---------------------------------------------------------------------------
def jpeg(img, q):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


ATTACKS = {
    "none": lambda x: x,
    "jpeg75": lambda x: jpeg(x, 75),
    "jpeg40": lambda x: jpeg(x, 40),
    "resize50%": lambda x: cv2.resize(cv2.resize(x, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA),
                                      (x.shape[1], x.shape[0])),
    "noise+denoise": lambda x: cv2.fastNlMeansDenoisingColored(
        np.clip(x + np.random.default_rng(0).normal(0, 12, x.shape), 0, 255).astype(np.uint8), None, 7, 7, 7, 21),
}


def ocr_words(img):
    if not shutil.which("tesseract"):
        return None
    ok, buf = cv2.imencode(".png", img)
    p = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "11"], input=buf.tobytes(),
                       capture_output=True)
    return [w for w in p.stdout.decode(errors="ignore").split() if len(w) >= 3 and w.isalpha()]


def cmd_test(path, out):
    os.makedirs(out, exist_ok=True)
    img = cv2.imread(path)
    if max(img.shape[:2]) < 1000:                       # give the OCR a fair chance
        s = 1000 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    base_words = ocr_words(img) or []
    base = set(base_words)
    rows = []
    print("SCRIBBLE: what does an OCR read? (tesseract; 'real kept' = share of the clean image's words still read)")
    print(f"{'style':>7} {'opacity':>8} {'PSNR dB':>8} {'attack':>8} {'decoys read':>12} {'junk words':>11} {'real kept':>10}")
    for style, op in [(st, o) for st in ("glyphs", "words") for o in (0.01, 0.03, 0.05, 0.10, 0.20, 0.40)]:
        sc = scribble(img, op, seed=1, style=style)
        cv2.imwrite(os.path.join(out, f"scribble_{style}_{int(op * 100):02d}.jpg"), sc)
        psnr = cv2.PSNR(img, sc)
        for att in ("none", "jpeg75"):
            words = ocr_words(ATTACKS[att](sc)) or []
            new = [w for w in words if w not in base]
            decoys = [w for w in new if w.lower() in DECOY_WORDS]
            kept = (sum(w in set(words) for w in base) / len(base)) if base else float("nan")
            print(f"{style:>7} {op:>8.2f} {psnr:>8.1f} {att:>8} {len(decoys):>12} {len(new):>11} {kept:>10.0%}")
            rows.append({"style": style, "opacity": op, "attack": att, "psnr": round(psnr, 1), "decoy_words": decoys,
                         "junk_words": len(new), "real_kept": kept})

    tag = secrets.token_bytes(4)
    sg = sign(img, tag)
    print("\nSIGN: does the invisible ownership mark survive? (bit accuracy, 1.0 intact, ~0.5 destroyed)")
    print(f"  PSNR after signing: {cv2.PSNR(img, sg):.1f} dB")
    wm = {}
    for name, f in ATTACKS.items():
        wm[name] = round(verify(f(sg), tag), 3)
        print(f"  {name:<14} {wm[name]:.3f}")
    wm["unsigned_control"] = round(verify(img, tag), 3)
    print(f"  {'unsigned ctrl':<14} {wm['unsigned_control']:.3f}")
    json.dump({"scribble": rows, "watermark": wm}, open(os.path.join(out, "marks_summary.json"), "w"), indent=2)
    print("report ->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test"])
    ap.add_argument("image")
    ap.add_argument("-o", "--out", default="report_marks")
    a = ap.parse_args()
    cmd_test(a.image, a.out)
