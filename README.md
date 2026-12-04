# dataPoisoning

Files for the Hacking the Apocalypse project, chapter 3: counter-surveillance.

## Face Blocker Camera (infocam)

Turns a computer and any camera into a camera that only keeps photos with every face covered.

### Start here (Windows)

1. Install Python 3.12 from https://www.python.org/downloads and tick "Add python.exe to PATH".
2. On this page click **Code**, then **Download ZIP**, then right-click the ZIP and choose **Extract All**.
3. Open the `infocam\camera` folder, click the address bar, type `powershell`, and press Enter.
4. Run the commands:

```
powershell -ExecutionPolicy Bypass -File setup.ps1                      # once: installs everything
powershell -ExecutionPolicy Bypass -File cams.ps1                       # list cameras and their numbers
powershell -ExecutionPolicy Bypass -File start.ps1 --cam 1              # live camera; space saves a covered photo
powershell -ExecutionPolicy Bypass -File watch.ps1 "C:\path\to\folder"  # cover every new photo saved into a folder
.\.venv\Scripts\python.exe infocam.py process "C:\path\to\folder"       # cover photos you already have
.\.venv\Scripts\python.exe infocam.py --help                            # every command and option
```

Covered photos go to `infocam\camera\out`. Choose the cover style with `--faces blank|black|white|blur|pixelate`.

### Mac / Linux

```
cd infocam/camera
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps invisible-watermark
python infocam.py --help
```

### What is in here

| Folder | What it is |
|---|---|
| `infocam/camera` | The program (`infocam.py`), the Windows scripts, the proof check (`check.py`), and example results. Details: [infocam/camera/README.md](infocam/camera/README.md) |
| `infocam/scrubber` | Shared face tools and the two AI models. Details: [infocam/scrubber/README.md](infocam/scrubber/README.md) |
