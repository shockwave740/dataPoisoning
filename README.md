# dataPoisoning

Files for the Hacking the Apocalypse project, chapter 3: counter-surveillance.

## Face Blocker Camera (infocam)

Turns a computer and any camera into a camera that only keeps photos with every face covered.

### Start here (Windows)

1. Install Python 3.12 from https://www.python.org/downloads and tick "Add python.exe to PATH".
2. On this page click **Code**, then **Download ZIP**, then right-click the ZIP and choose **Extract All**.
3. Open the `infocam\camera` folder, click the address bar, type `powershell`, and press Enter.
4. Run setup once:

```
powershell -ExecutionPolicy Bypass -File setup.ps1
```

### Commands

```
powershell -ExecutionPolicy Bypass -File cams.ps1                       # list cameras and their numbers
powershell -ExecutionPolicy Bypass -File start.ps1 --cam 1              # live camera; space saves a covered photo
powershell -ExecutionPolicy Bypass -File watch.ps1 "C:\path\to\folder"  # cover every new photo saved into a folder
.\.venv\Scripts\python.exe infocam.py process "C:\path\to\folder"       # cover photos you already have
.\.venv\Scripts\python.exe infocam.py --help                            # every command and option
```

Covered photos go to `infocam\camera\out` with random names and no metadata.

### Options

Add any of these to the end of a command. They can be combined.

**Face cover style** (live, watch, and process)

| Add | What it does |
|---|---|
| `--faces blank` | Soft oval in the face's average color (default) |
| `--faces black` | Solid black box |
| `--faces white` | Solid white box |
| `--faces blur` | Heavy blur |
| `--faces pixelate` | Heavy pixelation, about 5 blocks across the face |

**Live camera** (start.ps1)

| Add | What it does |
|---|---|
| `--cam 0`, `--cam 1`, ... | Which camera. Left out: the highest-numbered working camera |
| `--preview covered` | The window shows the covered view instead of green boxes (use on a projector) |
| `--fullscreen` | Fill the screen or projector |
| `-o C:\folder` | Save somewhere other than `camera\out` |

Keys in the live window (click the window first):

| Key | What it does |
|---|---|
| `space` | Save a covered photo |
| `p` | Switch the preview between green boxes and covered |
| `n` | Switch to the next camera |
| `v` | Start or stop a covered video clip |
| `f` | Full screen on or off |
| `q` or `Esc` | Quit |

**Watch a folder** (watch.ps1). Put options after the folder.

| Add | What it does |
|---|---|
| `--originals delete` | Delete the uncovered original after it is covered (what happens by default, since no vault key is set up) |
| `--originals keep` | Keep an uncovered copy in a folder named `infocam_originals_UNCOVERED` next to the watched folder |
| `--originals vault` | Keep an encrypted copy. Make the key first with `.\.venv\Scripts\python.exe ..\scrubber\scrubber.py keygen` |

Running `watch.ps1` with no folder finds the newest photo saved in the last 15 minutes (take one in HoverCam Flex first) and asks whether to watch its folder.

**Process photos you already have** (infocam.py process)

| Add | What it does |
|---|---|
| `-o C:\folder` | Save the covered copies somewhere other than `camera\out` |
| `--voice off` | Video files only: keep the sound as it is. By default, speech in the sound is turned down |

A single file works too: `infocam.py process "C:\path\to\photo.jpg"`.

### Examples

```
powershell -ExecutionPolicy Bypass -File start.ps1 --cam 1 --faces black
powershell -ExecutionPolicy Bypass -File start.ps1 --cam 1 --faces blur --preview covered --fullscreen
powershell -ExecutionPolicy Bypass -File watch.ps1 "C:\Users\you\Pictures\HoverCam" --faces pixelate
powershell -ExecutionPolicy Bypass -File watch.ps1 "C:\Users\you\Pictures\HoverCam" --faces white --originals keep
.\.venv\Scripts\python.exe infocam.py process "C:\Users\you\Pictures\class" --faces black -o "C:\Users\you\Pictures\covered"
```

### Check the results (optional)

```
.\.venv\Scripts\python.exe check.py --fetch     # one time: downloads a larger face recognizer (about 280 MB)
.\.venv\Scripts\python.exe check.py             # grades the last process run: can faces still be found or identified, what metadata is left
```

### Mac / Linux

```
cd infocam/camera
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps invisible-watermark
```

Then use `python infocam.py cams`, `python infocam.py live --cam 1`, `python infocam.py watch FOLDER`, and `python infocam.py process FOLDER`, with the same options.

### What is in here

| Folder | What it is |
|---|---|
| `infocam/camera` | The program (`infocam.py`), the Windows scripts, the proof check (`check.py`), and example results. Details: [infocam/camera/README.md](infocam/camera/README.md) |
| `infocam/scrubber` | Shared face tools and the two AI models. Details: [infocam/scrubber/README.md](infocam/scrubber/README.md) |
