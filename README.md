# in-cabin-cv

Jetson Orin Nano focused benchmark project (CUDA-enabled YOLO on-device).

## Scope

This repository is maintained for:

- Jetson Orin Nano
- Ubuntu 22.04 (JetPack 6.2 / L4T r36.4)
- Python 3.10

Other Jetson boards or JetPack versions are currently out of scope for this repo's package-management workflow.

## Package Management Policy

Use `pipenv` as the project package manager.

- `Pipfile` is the source-of-truth for Python package intent.
- `Pipfile.lock` is committed for reproducibility.
- NVIDIA-specific `torch` and source-built `torchvision` are installed manually after `pipenv sync`.

Do not run broad upgrades like `pipenv update` or `pip install -U torch torchvision` on this Jetson environment.

## Supported Stack (Validated)

- CUDA: 12.6
- `torch==2.5.0a0+872d972e41.nv24.08` (NVIDIA Jetson wheel)
- `torchvision==0.20.0a0` (built from source tag `v0.20.0` against installed torch)
- `ultralytics==8.4.14`
- `numpy==1.26.1`
- `opencv-python==4.10.0.84`

## Setup (Jetson Orin Nano)

1. Install system prerequisites:

```bash
sudo apt-get update
sudo apt-get install -y python3-pip python3-venv libopenblas-dev
python3 -m pip install --user pipenv
```

2. Create local Pipenv environment and sync project deps:

```bash
cd ~/src/cv-yolo-benchmark
export PATH="$HOME/.local/bin:$PATH"
PIPENV_VENV_IN_PROJECT=1 pipenv --python 3.10
PIPENV_VENV_IN_PROJECT=1 pipenv sync
```

3. Install cuSPARSELt prerequisite:

```bash
cd ~/src
sudo bash ./install_cusparselt.sh
```

4. Install Jetson-specific PyTorch stack into project env:

```bash
cd ~/src/cv-yolo-benchmark
PIPENV_VENV_IN_PROJECT=1 pipenv run python -m pip install --no-cache-dir "numpy==1.26.1"
PIPENV_VENV_IN_PROJECT=1 pipenv run python -m pip install --no-cache-dir --no-deps \
  "https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl"
PIPENV_VENV_IN_PROJECT=1 pipenv run python -m pip install --no-cache-dir --force-reinstall --no-deps "opencv-python==4.10.0.84"
PIPENV_VENV_IN_PROJECT=1 pipenv run python -m pip install --no-cache-dir "setuptools==75.8.0"
PIPENV_VENV_IN_PROJECT=1 pipenv run python -m pip install --no-cache-dir --no-build-isolation --no-deps \
  "https://github.com/pytorch/vision/archive/refs/tags/v0.20.0.tar.gz"
```

5. Validate CUDA + YOLO:

```bash
cd ~/src/cv-yolo-benchmark
PIPENV_VENV_IN_PROJECT=1 pipenv run python - <<'PY'
import torch, torchvision
from ultralytics import YOLO
print("torch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("cuda:", torch.cuda.is_available(), torch.version.cuda)
print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
YOLO("yolo11n.pt")
print("YOLO load OK")
PY
```

Pre-download required YOLO weights (instead of waiting for first benchmark run):

```bash
PIPENV_VENV_IN_PROJECT=1 pipenv run python - <<'PY'
from ultralytics import YOLO
for w in ("yolo11n.pt", "yolo11n-cls.pt", "yolo11n-pose.pt"):
    YOLO(w)
print("Model weights ready.")
PY
```

## Prerequisites

- Python 3.10+
- PyCharm (latest)

## Project Setup (PyCharm)

1. Open this folder in PyCharm.
2. Go to `Settings` -> `Project: in-cabin-cv` -> `Python Interpreter`.
3. Click `Add Interpreter` -> `Add Local Interpreter`.
4. Choose `Existing` and select:
   - Linux/macOS: `.venv/bin/python`
5. Apply changes.

## Dependency Management

Use `pipenv` commands from project root:

```bash
export PATH="$HOME/.local/bin:$PATH"
PIPENV_VENV_IN_PROJECT=1 pipenv sync
```

Add/remove project-managed packages:

```bash
PIPENV_VENV_IN_PROJECT=1 pipenv install <pkg>
PIPENV_VENV_IN_PROJECT=1 pipenv uninstall <pkg>
PIPENV_VENV_IN_PROJECT=1 pipenv lock
```

Jetson exception:

- Keep `torch`/`torchvision` installation manual (commands above). Do not let Pipenv resolve them from PyPI.

## Model Weights

`stream_benchmark.py` defaults to the following smaller weights:

- `yolo11n.pt`
- `yolo11n-cls.pt`
- `yolo11n-pose.pt`

You can override with:

- `--detect-model <path_or_name>`
- `--classify-model <path_or_name>`
- `--pose-model <path_or_name>`

If they are not present, Ultralytics will download them automatically on first use.
Use the Quick Start pre-download snippet above to fetch them upfront.

## Benchmark Dashboard Notebook

After running benchmarks, open the notebook dashboard:

```bash
PIPENV_VENV_IN_PROJECT=1 pipenv run python -m notebook notebooks/benchmark_dashboard.ipynb
```

The notebook loads runs from `benchmarks/<timestamp>/` and visualizes:

- Per-model duration and utilization
- GPU power and telemetry trends
- Aggregate efficiency metrics
- Stream FPS/image-size stats (when `samples_pipeline.csv` exists)

## Streaming Benchmark (Camera Simulation)

Run a short smoke test:

```bash
XDG_CONFIG_HOME="$(pwd)/.config" PIPENV_VENV_IN_PROJECT=1 pipenv run python stream_benchmark.py \
  --sources videos \
  --duration-sec 20 \
  --target-fps 8 \
  --queue-size 32 \
  --max-latency-ms 1200 \
  --sample-interval 0.5 \
  --output-dir benchmarks
```

Run a realistic test:

```bash
XDG_CONFIG_HOME="$(pwd)/.config" PIPENV_VENV_IN_PROJECT=1 pipenv run python stream_benchmark.py \
  --sources videos \
  --duration-sec 300 \
  --target-fps 15 \
  --queue-size 64 \
  --max-latency-ms 1200 \
  --sample-interval 0.5 \
  --output-dir benchmarks
```

`stream_benchmark.py` now shows a live terminal progress bar with queue depth and process health.
Use `--no-progress` if you prefer plain logs.
By default, detect/classify/pose run concurrently in dedicated workers and fuse asynchronously.
Use `--model-sync` to force synchronized per-frame model execution.
Frames older than `--max-latency-ms` are dropped at inference dequeue to keep output near real-time.

Each run creates `benchmarks/<timestamp>/` with:

- `fused_results.jsonl`
- `samples_system.csv`
- `samples_pipeline.csv`
- `summary.json`, `summary.txt`
- `videos/camera_*_fused.mp4`
- `videos/grid_all_cameras.mp4`
