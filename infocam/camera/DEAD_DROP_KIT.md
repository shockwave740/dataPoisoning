# INFOCAM dead-drop kit: turn any computer + camera into the face-covering camera

The software is the device. You don't hand out hardware; you hand out a folder. Anyone who picks it up from the drop can turn a HoverCam Solo 8, a laptop's built-in webcam, or any USB camera on any Windows, Mac, or Linux computer into a camera that saves only face-covered photos.

```
   ┌──────────── THE DROP (offline, never on the internet) ────────────┐
   │ Pi Zero 2 W + power bank, hidden          NFC sticker / QR card    │
   │ runs its own WPA2 Wi-Fi "hotspot"  ◄──── holds: Wi-Fi name+password │
   │ serves http://10.42.0.1:8000  = the kit    + the kit's address      │
   └────────────────────────────┬──────────────────────────────────────┘
                                │ phone or laptop joins, downloads kit (~170 MB)
                                ▼
   ┌──────────── ANY COMPUTER + ANY CAMERA ───────────────────────────────────────┐
   │ Door A  LIVE : infocam live --cam N     camera ─► RAM ─► faces covered ─► save │  raw never on disk
   │ Door B  WATCH: HoverCam Flex saves ─► folder ─► infocam watch ─► same file,    │  raw on disk ~1 s,
   │               faces covered, original ─► encrypted vault                       │  then replaced
   └───────────────────────────────────────────────────────────────────────────────┘
```

## Why Wi-Fi and not NFC

An NFC tag holds about **0.9 KB** (NTAG216), and the kit is about **170 MB**. So the tag can't carry the data. It can only carry the **key to the door**: a Wi-Fi network name, password, and address. Phones read that, join the drop's own Wi-Fi, and download the kit from it at Wi-Fi speed. The drop is never connected to the internet, so there is nothing to trace or take down remotely.

| Carrier | Holds | Use it for |
|---|---|---|
| NFC sticker (NTAG215/216) | ≤ 0.9 KB | Wi-Fi join record + kit address. Android joins automatically; iPhone reads the address only |
| QR code card | ≤ ~3 KB | Same contents, and it works on every phone. Print it, laser-etch it, or hide it inside the brick |
| **Wi-Fi drop box** | as much as the SD card holds (GBs) | **The actual kit** |
| USB stick | GBs | Fallback when Wi-Fi isn't possible. Plug only into your own machine; public USB looks like juice-jacking. |

## Part 1: build the drop box (one time)

| Part | Item |
|---|---|
| Computer | Raspberry Pi Zero 2 W (or any Pi with Wi-Fi) + 32 GB microSD |
| Power | USB power bank, 10,000 mAh (about 20-30 h idle; my estimate, not measured) |
| Tag | NTAG215 or NTAG216 NFC sticker, and/or a printed QR card |
| Housing | Your fab: brick, book, wall plate, whatever hides it |

On the Pi (Raspberry Pi OS Lite, 64-bit), with the kit folder copied to `/home/pi/kit`:

```bash
# 1. its own Wi-Fi network, WPA2, no internet
sudo nmcli dev wifi hotspot ifname wlan0 ssid "infourboros-drop" password "pick-a-long-passphrase"
sudo nmcli connection modify Hotspot connection.autoconnect yes      # comes back after reboot
# the Pi is now 10.42.0.1 on that network

# 2. serve the kit, read-only, on boot
crontab -e
@reboot cd /home/pi/kit && python3 -m http.server 8000 --bind 10.42.0.1
```

Write the tag (any NFC-writer phone app, e.g. NXP TagWriter): one **Wi-Fi record** (SSID + password) and one **URL record** `http://10.42.0.1:8000`.
The QR card says the same thing as text: `WIFI:T:WPA;S:infourboros-drop;P:pick-a-long-passphrase;;` plus a second QR with `http://10.42.0.1:8000`.

"Secured" means: WPA2 with a long passphrase that you hand over in person or put on the tag, a hidden box, and no internet uplink. The Pi only serves files. It never receives them.

## Part 2: what goes in the kit folder

```
kit/
├── camera/            infocam.py, check.py, marks.py, requirements.txt, README.md, this file
├── scrubber/          scrubber.py, adversary.py, get_models.py
│   └── models/        det_500m.onnx (2.5 MB) + w600k_mbf.onnx  ← run get_models.py BEFORE packing
└── wheels/
    ├── win/           pip packages for Windows
    ├── mac/           pip packages for macOS (Apple silicon)
    └── linux/         pip packages for Linux / Raspberry Pi
```

Build `wheels/` on any internet-connected machine, once (repeat each pair with `mac` + `macosx_11_0_arm64`, `linux` + `manylinux2014_x86_64` or `manylinux2014_aarch64`):

```bash
cd kit/camera
pip download -r requirements.txt   -d ../wheels/win --only-binary=:all: --platform win_amd64 --python-version 3.12
pip download --no-deps invisible-watermark -d ../wheels/win --only-binary=:all: --platform win_amd64 --python-version 3.12
python ../scrubber/get_models.py          # face models into kit/scrubber/models (needs internet once)
```

Then the person at the drop needs **Python 3.12** and nothing from the internet. Put the Python installer in the kit too (python.org: `python-3.12.x-amd64.exe` / `.pkg`). Expected size: about 150-200 MB per OS. That is an estimate; I measured 260 MB for the Linux set including numpy/OpenCV.

## Part 3: install on any computer (offline)

**Windows (PowerShell)**
```powershell
cd kit\camera
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned      # only if the next line is blocked
.venv\Scripts\Activate.ps1
pip install --no-index --find-links ..\wheels\win -r requirements.txt
pip install --no-index --find-links ..\wheels\win --no-deps invisible-watermark
python infocam.py --help                                   # should print the command list
```
**macOS / Linux**
```bash
cd kit/camera
python3.12 -m venv .venv && source .venv/bin/activate
pip install --no-index --find-links ../wheels/mac -r requirements.txt     # or ../wheels/linux
pip install --no-index --find-links ../wheels/mac --no-deps invisible-watermark
python infocam.py --help
```
`--no-index` means pip never touches the internet: it installs only from the kit's `wheels` folder. Everything lands inside `camera/.venv`. Nothing is installed system-wide, and deleting `.venv` uninstalls it all.

Optional: `python ../scrubber/scrubber.py keygen`, then move `vault_private.pem` to a separate USB stick. Without a key, watch mode deletes originals instead of vaulting them.

## Part 4: plug in the camera

### HoverCam Solo 8
It is a standard USB (UVC) camera, so it works two ways:

**Door A: LIVE (recommended: the raw image never touches the disk)**
```bash
python infocam.py live --cam 1 --fullscreen
```
* `--cam 0` is usually the laptop's built-in webcam, and `--cam 1` is the HoverCam. If you get the wrong one, try 2.
* The window shows only the covered feed, so it is safe to put on a projector.
* **space** = save photo, **v** = start/stop clip, **f** = fullscreen, **q** = quit. Files go to `camera/out/`.
* Close HoverCam Flex first. Only one app can hold the camera at a time.

**Door B: WATCH (keep using HoverCam Flex as normal)**
1. In Flex, open **Settings** and find the save/storage location. Pick a folder, e.g. `Documents\HoverCam`. (I couldn't confirm Flex's exact default path, so set it yourself.)
2. Run:
   ```bash
   python infocam.py watch "C:\Users\<you>\Documents\HoverCam"
   ```
3. Take pictures in Flex as usual. Within about a second, each new photo in that folder is **overwritten in place** with the face-covered version (same name). The uncovered original is encrypted to `camera/vault/`.
4. Honest limit: Flex writes the uncovered photo first, so it exists on disk for about a second. Deleting a file on an SSD doesn't guarantee it is unrecoverable. If that matters, use Door A.

### Laptop webcam / any USB camera
Same commands. `--cam 0` is usually the built-in one. For Door B, point `watch` at wherever the camera app saves: Windows Camera saves to `Pictures\Camera Roll`, and on Mac, Photo Booth exports or a Desktop folder.

### Choose how faces are covered
`--faces blank` (default), `black`, `white`, `blur` (heavy), or `pixelate` (heavy). All five measured the same: **4% of faces still identifiable**. Those were faces the detector never found, not weak covering.

### Optional extras
`--sign 1a2b3c4d` invisible ownership tag (tracking) · `--meta decoy` plausible false EXIF · `--scribble 0.03` faint glyph layer (measured: does nothing to OCR at invisible strength)

## Checks before you trust it
0. The `pip download` wheel step above was written to pip's documented flags but not run end-to-end; do one dry run on a second machine before the drop.
1. Run `python check.py --fetch` once on an internet machine, and pack `camera/judge/` (190 MB) into the kit if you want field checks.
2. Take 10 test photos of yourself, then run `python infocam.py process <folder>` and `python check.py`. The "identified" column should read 0-5%.
