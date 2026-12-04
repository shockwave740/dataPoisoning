# INFOCAM: a camera that edits before it saves

**Setting it up on a HoverCam / any computer, or packing it for a dead drop: see [DEAD_DROP_KIT.md](DEAD_DROP_KIT.md).**

The camera covers every face **in RAM, before the JPEG is written**. An unprotected file never touches the SD card.
It reuses `../scrubber/` (face detector, blur, voice gate, vault, ffmpeg). Nothing in it uses the network.

```
 Camera Module 3 / USB doc-cam ──► frame in RAM ──► [1] find faces (SCRFD)  ──► blank (default) / black / white / heavy blur / heavy pixelate
                                                   [2] redact boxes (objects you drag or list)
                                                   [3] optional: faint scribble, invisible ownership mark
                                                   ──► JPEG ──► [4] metadata: strip (default) | blank | decoy
                                                   ──► out/ic_<random>.jpg       (the filename gives nothing away either)
 USB mic (clips/memos) ──► RAM ──► voice gate: mute speech-band audio (switch off with --voice off)
```

| File | What it is |
|---|---|
| `infocam.py` | The camera. Commands: `live`, `watch`, `photo`, `run` (Pi button), `clip`, `memo`, `process`. No automatic/timed capture: every photo is a person's choice |
| `check.py` | The proof check: an independent, larger face model grades the output after JPEG re-encode, then reads back the metadata |
| `marks.py` | Optional faint-scribble layer and invisible ownership mark, plus a test of both |
| `examples/` | Before/after images and the JSON numbers quoted below |

## Run it

```bash
# laptop or Pi (Raspberry Pi OS 64-bit). Reuses the scrubber venv.
cd scrubber && python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt piexif && python get_models.py
cd ../camera

python infocam.py live --cam 1 --fullscreen    # doc cam (HoverCam) -> window/projector, space = save covered photo
python infocam.py watch ~/Documents/HoverCam   # THE CORE DEMO: any photo saved into this folder is covered in place
python infocam.py photo                        # one protected photo
python infocam.py run                          # Pi: tap button = photo, hold 1 s = clip start/stop
python infocam.py process ~/Pictures/class     # protect files you already have

# switches
--faces blank|black|white|blur|pixelate   --meta strip|blank|decoy   --voice mute|duck|off
--sign 1a2b3c4d   (invisible ownership tag for tracking copies)
--redact 0.55,0.55,0.95,0.95  (hide a region, as 0-1 fractions; in live mode just drag a box with the mouse)
```

`live` needs a screen, so install `opencv-python<5` instead of `opencv-python-headless<5` there.
**Pin OpenCV below 5.** OpenCV 5 removed the Haar API, and `pip install invisible-watermark` quietly pulls in OpenCV 5. I hit that during testing.
Settings are saved to `infocam.json` the first time it runs.

## Measured results (run in the cloud box, 2026-11-18)

Test set: your uploaded photo, the 5 s tilt-sweep clip from `blur/examples` (sampled every 10th frame), and a voice memo I made with a speech synthesizer over wind and hum noise. That comes to 49 judge-found faces. It is a small set, so rerun `check.py` on your own photos before you quote these numbers.

Judge = SCRFD-10G + ArcFace-R50, a detector about 7x larger than the camera's own SCRFD-500M. "Identified" means ArcFace, aligned exactly where the face was, still matches the original face (cosine > 0.35).

![faces](examples/faces_original_blur_blank.jpg)
*The percentages in the labels are pooled across all 49 test faces, not just this frame.*

| Face mode | Still detected (lossless / JPEG q40) | **Still identified** (lossless / q40) |
|---|---|---|
| light blur (old scrubber setting) | 69% / 69% | **65% / 59%** |
| light pixelate (old scrubber setting) | 2% / 4% | **37% / 37%** |
| **heavy blur** (face shrunk to 4 px, then smeared) | 2% / 4% | **4% / 4%** |
| **heavy pixelate** (5 blocks across) | 0% / 0% | **4% / 4%** |
| **black box** | 0% / 0% | **4% / 4%** |
| **white box** | 0% / 0% | **4% / 4%** |
| **blank** oval (default) | 6% / 8% | **4% / 4%** |

* **A light blur is theater against a modern recognizer**: 2 out of 3 faces still matched. Every *heavy* mode works equally well, so pick by look.
* The 4% left in every mode is the same 2 frames, where a person half-hidden behind another person was never detected, so nothing covered them. That is the real weak point: detection, not covering.
* JPEG re-encoding changes nothing. Covering is one-way, so there is nothing for compression to undo.

| Metadata | Result |
|---|---|
| strip | Test photo had GPS + time + device injected. After: **no EXIF at all**. The clip had `creation_time` + `location`; after: **none**. |
| decoy | Writes plausible device, time, and GPS from your config (`decoy.devices`, `decoy.places`). The real GPS appeared in 0 of 4 outputs. |

| Voice gate (synthetic speech, ground truth known) | memo | clip |
|---|---|---|
| Speech energy removed | −13.6 dB | −8.8 dB |
| Speech time muted by more than 20 dB | 85% | 80% |
| Non-speech time muted (false alarms) | 0% | 0% |

The voice gate **turns speech down, but it does not remove it**. 15-20% of speech time leaks, mostly word onsets. That was not tested with a speech recognizer (the Vosk model download is blocked here). Run `check.py --vosk <model>` on a laptop before claiming anything.

Speed (4-core cloud CPU, not a Pi): SCRFD alone runs at **60 fps at 640 px** and 20 fps at 1280 px. Adding Haar (`--detector both`) drops it to 3 fps, which is why the default is now `dnn`. Expect roughly 3-5x slower on a Pi 5. That is a guess; it has not been measured.

## The faint scribble idea (measured: it does nothing at invisible strength)

![glyphs](examples/glyphs_5_20_40.jpg)

`--scribble 0.03` overlays **fake glyphs**: half of one random letter fused to the other half of another, plus a hook stroke, each rotated to a random angle and scaled at random. Random-angle scribbles go on top. The pattern is new every photo. (`style="words"` uses real decoy words instead.) OCR'd with Tesseract on a printed-text page:

| Opacity | Visible? (PSNR) | Junk read, glyphs / words | Real text still read, glyphs / words |
|---|---|---|---|
| 1-10% | invisible to faint (47-29 dB) | **0 / 0** | 100% / 100% |
| 20% | clearly visible (24 dB) | 2 / 0 | 94% / 100% |
| 40% | heavy (18 dB) | 26 / 29 | 22% / 46% |

At an opacity a person can't see, the OCR can't see it either. It only "reads wrong" once a human can see it plainly, and then it hurts human readers too. Fake glyphs damage reading more than real words do, but only at visible strength. I could only test OCR here, not a big vision model; those are trained to ignore faint texture, so I expect the same result. It stays as a switch, but don't present it as protection.

**What actually matches "signing your art"** is the invisible ownership mark (`--sign 1a2b3c4d`). It is a 32-bit tag hidden in the frequency domain. It **proves** a copy came from you; it does not **stop** anyone using it.

| Mark survives... | none | JPEG q75 | JPEG q40 | resize 50% | noise + denoise |
|---|---|---|---|---|---|
| photo | 100% | 100% | 41% (gone) | 100% | 94% |
| text page | 100% | 78% | gone | 100% | gone |

For real "this is mine" provenance, the standard is **C2PA** (signed capture manifests; `c2patool` can sign on the Pi). It records origin. It doesn't prevent anything either.

## How Nightshade works

Glaze and Mist try to **hide** your style from a model. Nightshade (Shan et al., IEEE S&P 2024, same UChicago team as Glaze) **attacks the model**. It is the purest version of this project's thesis: a plausible decoy that gets ingested and corrupts the model downstream.

```
 your photo of a DOG ──► Nightshade ──► still looks like a dog to people
                          │
                          └─ pixels nudged (small, optimized) so the model's IMAGE ENCODER
                             reads its features as a CAT

 scraper grabs it with its caption "a dog in the park"  ──► training pair: text "dog" ↔ features "cat"
 a few hundred of these in a training set  ──► prompt "dog" starts producing cats
                                            ──► bleeds into nearby concepts (puppy, wolf, husky)
```

* **How it picks the nudge:** take an anchor image of the target concept (a generated cat), then optimize your image so that its encoding through Stable Diffusion's image encoder lands near the cat's, with a cap on how much it is allowed to change visually.
* **Why so few are needed:** a single concept like "dog" has relatively few training images compared with the whole dataset, so a few hundred consistent poisons can outweigh them. The paper reports that around 100-300 samples shifted a concept in their tests.
* **What it doesn't do:** it does not protect your own image from being copied. It only punishes a model that trains on it without asking, and only if the scraper doesn't clean it first. The noisy-upscaling step from the paper below, and LightShed (2025), are exactly that cleanup.
* **Project-rule flag:** Nightshade degrades a model that other people use. That sits close to this project's line about "nothing that sabotages a shared service others rely on". Studying and measuring it is fine. Releasing poisoned images onto public sites is the part to discuss with your instructor before you do it.
* It is a closed Windows/Mac app, so it can't run on the Pi. It also didn't belong in the camera: faces of people in your class aren't art you are defending.

## What the robust-style-mimicry GitHub is actually saying

It is **the attack, not a protection**. Hönig, Rando, Carlini and Tramèr (2024) took art protected with Glaze, Mist, and Anti-DreamBooth and asked: what if the forger does a little cleanup first?

| Step | Their script | What it does |
|---|---|---|
| 1 | `noise.py` | Add a bit of Gaussian noise. This drowns out the protective perturbation. |
| 2 | `upscale.py` | Run the Stable Diffusion x4 upscaler. It "repaints" the image clean. |
| 3 | `caption.py` | Auto-caption with BLIP-2 |
| 4 | `finetune.py` | Fine-tune SD 2.1 on the cleaned images (needs a 24-48 GB GPU) |
| 5 | `generate.py` | Generate "in the style of" images |

Result: in a user study, mimicry from cleaned protected art was **about as good as mimicry from unprotected art**. So the answer to your question is both. They used a different tactic (cheap off-the-shelf preprocessing), and that tactic shows the protections are pointless against anyone willing to take one extra step. They only stop a lazy, naive scraper. The authors' warning is that the protections give artists a false sense of security.
- **Nightshade** was not in that paper. It is a different threat: it poisons a base model trained on many scraped images, rather than blocking one person's fine-tune. **LightShed (Cambridge, 2025)** showed that Glaze/Nightshade-style perturbations can be detected and stripped in about 99% of cases.
- **ibis Paint "AI Disturbance"** (added May 2024) is the same family: an adversarial-noise layer you toggle on export, aimed at img2img/LoRA copying. ibis Paint itself doesn't guarantee it works. I couldn't confirm from the coverage whether it is Prime-only. **ArtShield** and similar web tools are also this family. I found no independent test of either, and the noisy-upscaling step above is exactly what removes this kind of noise.
- That is why INFOCAM covers faces instead of cloaking them: a covered face has nothing to "clean back".

## Poisoning or anonymizing at the source (furthest upstream)

Moving upstream means fewer copies exist that you don't control.

| Layer (most upstream first) | What | Status |
|---|---|---|
| 0. Optics | Physical: lens cover, IR-reflective glasses or patches on **your own** face/body | Fab project; measure with `check.py` |
| 1. Sensor → RAM | Cover faces before any file exists (this camera) | **Built, measured** |
| 2. Sensor fingerprint (PRNU) | Every sensor leaves a noise "fingerprint" that links all your photos to one camera. Randomize it per shot (denoise + fresh synthetic noise, tiny random warp) | Next build: needs ~20 photos from one camera to measure linkage before/after |
| 3. Capture metadata | Strip, or write plausible decoys (`--meta decoy`) | **Built**. Caveat: the decoy has to match the pixels (daylight vs night, snow vs summer), or it gets flagged. Time-shift keeps day/night. |
| 4. Filename / timing | Random names, no timestamps (built); batch-release photos later instead of live posting | Partly built |
| 5. Platform | Most social sites strip EXIF on upload, so decoy EXIF only reaches places that keep it: cloud backup, email, file-sharing, messaging-as-file | Note for the writeup |

## Pi parts and wiring

| Part | Exact item |
|---|---|
| Computer | Raspberry Pi 5, 8 GB + Active Cooler + official 27 W USB-C PSU |
| Camera | Camera Module 3 (or Wide) + Pi 5 200 mm mini-to-standard FFC cable; **or** any UVC USB document camera / webcam |
| Mic (only for clips/memos) | Any USB mini mic or USB lavalier; set `audio_device` to `plughw:1,0` (find it with `arecord -l`) |
| Shutter | 1x 12 mm momentary push button |
| Status light | 1x common-cathode RGB LED + 3x 330 Ω resistors |
| Storage | 64 GB A2 microSD |

```
Button : one leg -> GPIO17 (pin 11)   other leg -> GND (pin 9)        internal pull-up, no resistor
LED R  : GPIO22 (pin 15) -> 330Ω -> R leg
LED G  : GPIO27 (pin 13) -> 330Ω -> G leg
LED B  : GPIO24 (pin 18) -> 330Ω -> B leg
LED common cathode (longest leg) -> GND (pin 14)
LED colors: green = ready, orange = processing, red = recording clip, purple = error
```

Autostart on boot: `crontab -e` and add `@reboot cd /home/pi/infourboros/camera && /home/pi/infourboros/scrubber/.venv/bin/python infocam.py run >> infocam.log 2>&1`

## Not tested yet (honest list)

* Nothing has run on a real HoverCam, Pi, or picamera2 yet. `watch` was tested by writing a photo into a folder in chunks the way a capture app does: it was covered in place within about 1 s, its EXIF/GPS was gone, and the vaulted original decrypted back bit-for-bit. `live` needs a screen and couldn't run here.
* The face test set is small (one photo plus one clip). Faces that are partly hidden behind another person are the main miss.
* The voice gate has not been checked with ASR. It mutes speech-band energy, not a specific voice.
