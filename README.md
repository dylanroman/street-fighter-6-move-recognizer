# SF6 Move & Input Recognizer

Recognizes Chun-Li's normal moves in Street Fighter 6 gameplay video and recovers the
inputs that produced them.

## Where the main training code is

The move classifier (ST-GCN++) is trained in
**[`notebooks/05_train_stgcn.ipynb`](notebooks/05_train_stgcn.ipynb)**. It trains on the
clips made by [`notebooks/04_autolabel.ipynb`](notebooks/04_autolabel.ipynb) from Training
Mode recordings, and saves the model to `models/stgcn/chunli/`. The helper functions it
uses are in [`src/sf6mr/`](src/sf6mr/) (`windows.py` builds the training windows,
`events.py` turns predictions into moves), and its settings are in the `classifier:`
section of [`configs/default.yaml`](configs/default.yaml).

The processed training data (`training_data_chunli.zip`, 61 MB: Chun-Li's skeletons and
labels from all 31 Training Mode recordings) is on the repository's **Releases** page.
Unzip it in the repository root, then run `05_train_stgcn` to retrain the model.

## Dependencies

The setup scripts in step 2 below install all of these.

| Dependency | Version | Used for |
|---|---|---|
| Python | 3.10 | |
| ffmpeg | 9.0.2 | writing the output videos |
| PyTorch / torchvision | 2.1.2 / 0.16.2 (`+cu121` on NVIDIA) | running and training the models |
| MMEngine | 0.10.7 | OpenMMLab model framework |
| MMCV | 2.1.0 | OpenMMLab operators (compiled from source on a Mac) |
| MMDetection | 3.3.0 | RTMDet person detector |
| MMPose | 1.3.2 | RTMPose skeleton model |
| MMAction2 | 1.2.0 | ST-GCN++ move classifier |
| NumPy | 1.26.4 | arrays (PyTorch 2.1 needs NumPy 1.x) |
| OpenCV | 4.10.0.84 | reading and drawing video frames |
| SciPy, pandas, scikit-learn, Matplotlib, PyYAML, tqdm, Pillow | see `requirements.txt` | maths, tables, metrics, plots, config, progress bars |
| papermill, ipykernel, pytest | see `requirements.txt` | running notebooks from the terminal, Jupyter kernel, tests |

The exact versions of everything are in [`requirements.txt`](requirements.txt) and the
setup scripts (`scripts/setup_env_mac.sh`, `scripts/setup_env_cuda.sh`).

## How to download and run the model

### 1. Download the code

```bash
git clone https://github.com/dylanroman/street-fighter-6-move-recognizer.git
cd street-fighter-6-move-recognizer
```

### 2. Install the requirements

You need **Python 3.10** and **ffmpeg**.

On a Mac with Apple Silicon:

```bash
brew install python@3.10 ffmpeg
xcode-select --install            # if you don't have the command line tools yet
bash scripts/setup_env_mac.sh     # takes 15-25 minutes
```

On Linux with an NVIDIA GPU (driver 530 or newer):

```bash
sudo apt install ffmpeg
bash scripts/setup_env_cuda.sh
```

On Windows with an NVIDIA GPU (driver 530 or newer), use WSL2, which runs Ubuntu inside
Windows with full access to the GPU. In PowerShell (as administrator):

```powershell
wsl --install -d Ubuntu-22.04
```

Restart, open **Ubuntu** from the Start menu, and run the Linux commands there (clone the
repository inside Ubuntu, then):

```bash
sudo apt update && sudo apt install -y python3.10 python3.10-venv python3.10-dev build-essential ffmpeg git
bash scripts/setup_env_cuda.sh
```

Don't install a CUDA driver inside Ubuntu: the normal Windows NVIDIA driver is used.

Then activate the environment and check it. The last line should say `OK`:

```bash
source .venv/bin/activate
python scripts/check_env.py
```

### 3. Download the model weights

The trained move classifier is already in the repository (`models/stgcn/chunli/`).
Download the pretrained person detector and pose model (about 150 MB):

```bash
python scripts/download_weights.py
```

(You can also download them from the repository's **Releases** page and put them in `models/`.)

### 4. Add a video

Use one of the two test videos, or your own.

**Test videos:** download `chun_li_mixed_01.mp4` and `chun_li_mixed_02.mp4` from the
repository's **Releases** page and put them in `data/raw/chunli/`. They are Training Mode
recordings (about 3 minutes each) of all 14 moves in random order, with walking,
crouching and jumping in between. The model never saw them during training. When you run
them in step 5, use these settings:

| Video | `VIDEO` | `PLAYER` |
|---|---|---|
| Test video 1 | `data/raw/chunli/chun_li_mixed_01.mp4` | `0` |
| Test video 2 | `data/raw/chunli/chun_li_mixed_02.mp4` | `0` |

**Your own video:** put a 1920×1080, 60 fps Street Fighter 6 video with Chun-Li in
`data/raw/`, for example `data/raw/my_match.mp4`.

### 5. Run the model

Run these four notebooks in order, with the `.venv` Python as the kernel. In each one, set
the parameters in the first cell and run all cells:

| Step | Notebook | Set in the first cell |
|---|---|---|
| a | `notebooks/02_detect_pose.ipynb` | `VIDEO = "data/raw/my_match.mp4"` |
| b | `notebooks/03_normalize.ipynb` | `VIDEO = "data/raw/my_match.mp4"` |
| c | `notebooks/05_classify.ipynb` | `VIDEO = "data/raw/my_match.mp4"`, `PLAYER = 0` if Chun-Li starts on the left, `1` if she starts on the right |
| d | `notebooks/06_timeline.ipynb` | `VIDEO = "data/raw/my_match.mp4"` |

Or run them all from the terminal:

```bash
V=data/raw/my_match.mp4
papermill -k python3 --cwd notebooks notebooks/02_detect_pose.ipynb /tmp/02.ipynb -p VIDEO $V
papermill -k python3 --cwd notebooks notebooks/03_normalize.ipynb  /tmp/03.ipynb -p VIDEO $V
papermill -k python3 --cwd notebooks notebooks/05_classify.ipynb   /tmp/05.ipynb -p VIDEO $V -p PLAYER 0
papermill -k python3 --cwd notebooks notebooks/06_timeline.ipynb   /tmp/06.ipynb -p VIDEO $V
```

The notebooks pick the GPU automatically: an NVIDIA GPU (Windows or Linux), else the
Apple GPU on a Mac, else the CPU. To choose yourself, set `OVERRIDES = ["device=cuda"]`
(or `mps`, `cpu`) in a notebook's first cell, or add `-p OVERRIDES '["device=cpu"]'` to
its papermill line.

### 6. See the results

Everything is written to `data/runs/my_match/`:

- **`timeline.mp4`**: the video with Chun-Li's skeleton, the move she is doing, and a
  scrolling list of the inputs that produced it
- **`timeline.csv`**: every recognized move with its frame, time and input
- `events.csv`: the detected moves with their start and end frames
- `annotated.mp4`: both fighters' boxes and skeletons
