# The Scrubber — offline privacy node (milestone 1: laptop)

Blur faces and mute voices in your own photos, videos, and audio, fully offline.
The untouched original is locked in an encrypted vault that only a separate
"restore node" can open. A measurement harness grades the result against a
modern open face recognizer, so every claim is backed by a number.

## Block diagram

```
                ┌──────────────────────────── SCRUBBER NODE (no wifi) ───────────────────────────┐
  FRONT DOOR A  │                                                                               │
  webcam ───────┼─► LIVE mode ─┐                                                                │
                │              │    ┌─────────── Tier 0 core (AI-free) ───────────┐             │
  FRONT DOOR B  │              ├──► │ faces: Haar cascade ─► feathered blur        │──► scrubbed/ │──► share / upload
  USB / folder ─┼─► FILE mode ─┘    │ voice: band-energy + ZCR gate ─► mute/duck   │   (no EXIF,  │
  (jpg png mp4  │        │          │ metadata: dropped by re-encode               │    no tags)  │
   mov mp3 wav) │        │          └──────────────────────────────────────────────┘             │
                │        └──► original ─► AES-256-GCM ─► key wrapped with PUBLIC key ─► vault/   │
                └───────────────────────────────────────────────────────────────────────────────┘
                                                                                      │
                     ┌──────── RESTORE NODE (holds PRIVATE key on its own USB) ───────┘
                     └─► python scrubber.py restore vault/  ─► original, bit-for-bit

  MEASUREMENT (separate, laptop):  originals ─► SCRFD detector + ArcFace recognizer ◄─ scrubbed (+ JPEG q90..q30)
                                   = detect rate, identify rate, Haar miss rate, survival through compression
```

| File | What it is |
|---|---|
| `scrubber.py` | The node: `keygen`, `file`, `live`, `restore` |
| `measure.py` | The harness: `images`, `video`, `audio` |
| `adversary.py` | SCRFD + ArcFace via onnxruntime (the "surveillance side") |
| `get_models.py` | One-time download of the two adversary models (~120 MB zip, keeps 16 MB) |
| `sample_report/` | Output from my smoke-test run (stock test images, not your data) |

## 1. Set up the laptop (one time, needs internet once)

Python 3.10 to 3.13. Check with `python3 --version` (Windows: `py --version`).

**macOS / Linux**
```bash
cd scrubber
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python get_models.py
python scrubber.py keygen
```

**Windows (PowerShell)**
```powershell
cd scrubber
py -m venv .venv
.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
python get_models.py
python scrubber.py keygen
```

`keygen` writes `keys/vault_public.pem` (stays here) and `keys/vault_private.pem`.
**Move the private key to a separate USB stick.** That stick is the restore node's key.
If you lose it, the vault cannot be opened. That is the point.

Now turn wifi off. Everything below runs offline.

## 2. Run it

```bash
# FILE mode: a single file, a folder, or a mounted USB drive
python scrubber.py file ~/Pictures/test -o scrubbed --vault vault

# LIVE mode: webcam preview, blur applied in real time
python scrubber.py live                    # q quit | b before/after | s snapshot | r record
python scrubber.py live --source 1         # second camera
python scrubber.py live --keep-raw         # also vault the raw snapshot/recording, encrypted

# RESTORE node (with the private-key USB plugged in)
python scrubber.py restore vault -o restored --key /Volumes/KEY/vault_private.pem
```

Useful flags: `--mode pixelate`, `--detector dnn` (SCRFD instead of Haar: catches far
more faces but is no longer AI-free), `--audio-mode duck`, `--vad-db 6` (mute more
aggressively), `--no-vault`.

macOS will ask for camera permission for Terminal the first time. If the window
never opens, grant it in System Settings › Privacy & Security › Camera and rerun.

## 3. Measure it

Use **your own** photos (some frontal, some angled, some in low light, a couple of group
shots of just you if possible).

```bash
python measure.py images ~/Pictures/test                          # identity ref = the original photo
python measure.py images ~/Pictures/test --gallery ~/Pictures/me  # identity ref = other photos of you
python measure.py video  ~/Movies/clip.mov scrubbed/clip.mp4
python measure.py audio  memo.m4a scrubbed/memo.mp3 --vosk-model vosk-model-small-en-us-0.15
```

For the audio adversary: `pip install vosk`, then download and unzip
`vosk-model-small-en-us-0.15` from alphacephei.com/vosk/models (40 MB).

Each run writes `report/*_summary.json`, a per-face CSV, and `report/*_chart.png`.

| Metric | Meaning |
|---|---|
| Haar recall | Of the faces SCRFD finds in the original, how many the AI-free Haar also found |
| detect | Faces SCRFD still detects after scrubbing (a blurred head is still a head) |
| match | SCRFD detects it AND ArcFace links it to the identity (cosine > 0.35) |
| forced | Attacker knows where the face was, aligns there anyway, ArcFace links it |
| control | The original through the same pipeline. Must be ~100%, or the adversary is broken |
| ideal_blur | Blur on the adversary's own boxes: the ceiling if detection were perfect |

### What my smoke test showed (stock images, 12 faces; video 25 sampled frames)

These are real numbers from `sample_report/`, but the set is tiny and synthetic
(3 stock photos x 4 variants, 1 generated clip). Rerun on your own data before quoting anything.

| | lossless | JPEG q30 |
|---|---|---|
| Haar recall vs SCRFD | 10/12 (missed: 25° tilt, small face) | |
| Original: detected / identified | 100% / 100% | 100% / 100% |
| Scrubbed (Haar): still detected | 58% | 42% |
| Scrubbed (Haar): still identified (forced) | 17% | 25% |
| Ideal blur: still identified (forced) | 25% | 25% |
| Video, scrubbed (Haar): detected / identified | 68% / 0% | 60% / 0% |

Honest reading:
* **Blur hides identity better than it hides presence.** The adversary still finds
  roughly half of blurred faces. Blur is a visible "block", which is your thesis: it
  tells the system something was removed.
* **Some blurred faces still link back to the original photo** (forced alignment, same
  hair and outline). A wider blur or `--mode pixelate` may close this; measure it.
* **Compression does not undo blur** (it is one-way), so "survives JPEG" is trivially true
  for Tier 0. That metric only becomes interesting for Tier 1 cloaks/decoys.
* **Haar misses tilted and small faces**, and a missed face is left fully visible.
  That gap is a legitimate finding; `--detector dnn` is the fix at the cost of using a model.
* The voice gate was only tested on synthetic speech-like audio here (it muted 100% of
  the speech frames and left a low-frequency thump alone). The ASR test has not been run yet.

## 4. Raspberry Pi parts list (next milestone)

Same code, no changes, as long as you use a USB webcam.

| Part | Exact item | Why |
|---|---|---|
| Computer | Raspberry Pi 5, 8 GB (4 GB works) | My estimate: Haar at 480p around 10 fps on a Pi 5. Not measured yet |
| Power | Official Raspberry Pi 27 W USB-C PSU | Pi 5 throttles USB on weaker supplies |
| Cooling | Raspberry Pi Active Cooler | Sustained video processing |
| Storage | 64 GB A2 microSD (SanDisk Extreme / Samsung PRO Plus) | OS + models + vault |
| Camera (v1) | Any UVC USB webcam, e.g. Logitech C270 / C920 | Works with `cv2.VideoCapture`, zero code change |
| Camera (v2, optional) | Camera Module 3 + Pi 5 "mini-to-standard" 200 mm FFC cable | Needs a picamera2 front door (not built yet) |
| Mic (later) | USB lavalier or mini USB mic | Live voice gate (not in milestone 1) |
| Display | Raspberry Pi Touch Display 2 (7") or any HDMI monitor | Live preview; or run `--headless` |
| Drives | 2x USB 3 flash drives, labelled IN and KEY | IN = files to scrub, KEY = private key for the restore node |
| Controls | 2x 12 mm momentary buttons, 1x RGB LED, 330 Ω resistors, jumper wires | "Scrub USB" button + status light (GPIO script next milestone) |
| Enclosure | Your fab: laser-cut or 3D-printed | Camera window, button holes, vents over the cooler |

Pi setup: Raspberry Pi OS 64-bit (Bookworm), then the same commands as Linux above,
with `opencv-python-headless<5` instead of `opencv-python` if there is no screen.
Run `get_models.py` on the laptop and copy the `models/` folder over on a USB stick if
the Pi is never online.

## 5. Hard lines built into this

* Your own data only. The measurement folder should be photos of you.
* Tier 1 (next) will insert **synthetic** faces only (people who do not exist). Never a real person's face.
* Nothing here talks to a network after setup, touches shared services, or does anything but process local files.

## Known limits

* Haar misses profiles past ~45°, tilt past ~20°, small faces, and occluded faces.
* Voice gate mutes speech-band energy, not a specific voice; it can mute singing or noise and miss whispers.
* Video is re-encoded at a constant frame rate; variable-frame-rate phone clips can drift slightly against audio.
* LIVE mode is video only for now. In `--keep-raw` recording, the raw file sits in your temp folder as plaintext until you stop recording, then it is encrypted and deleted.
* Originals are never deleted automatically. Check that `restore` works, then delete them yourself.
