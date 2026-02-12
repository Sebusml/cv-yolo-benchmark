# in-cabin-cv

Python project configured for a local virtual environment and `Pipfile`-based dependency tracking.

## Quick Start (Fresh Clone)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip pipenv
PIPENV_VENV_IN_PROJECT=1 pipenv install
```

Pre-download required YOLO weights (instead of waiting for first benchmark run):

```bash
.venv/bin/python - <<'PY'
from ultralytics import YOLO
for w in ("yolo11x.pt", "yolo11x-cls.pt", "yolo11x-pose.pt"):
    YOLO(w)
print("Model weights ready.")
PY
```

## Prerequisites

- Python 3.12+
- PyCharm (latest)

## Project Setup (PyCharm)

1. Open this folder in PyCharm.
2. Go to `Settings` -> `Project: in-cabin-cv` -> `Python Interpreter`.
3. Click `Add Interpreter` -> `Add Local Interpreter`.
4. Choose `Existing` and select:
   - Linux/macOS: `.venv/bin/python`
   - Windows: `.venv\Scripts\python.exe`
5. Apply changes.

## Local Environment

This repo uses a local virtual environment directory:

- `.venv/` (ignored by git)

If needed, recreate it from the project root:

```bash
python3 -m venv .venv
```

## Dependency Management

This project keeps dependency metadata in `Pipfile`.

### Add a package

```bash
source .venv/bin/activate
pip install <package>
```

Then update `Pipfile` manually under `[packages]` to keep it in sync.

Example:

```toml
[packages]
numpy = "*"
```

### Optional: Pipenv Workflow

If you install `pipenv` locally, you can manage dependencies directly through `Pipfile`/`Pipfile.lock`:

```bash
pip install pipenv
PIPENV_VENV_IN_PROJECT=1 pipenv install
```

## Model Weights

`stream_benchmark.py` expects the following weights:

- `yolo11x.pt`
- `yolo11x-cls.pt`
- `yolo11x-pose.pt`

If they are not present, Ultralytics will download them automatically on first use.
Use the Quick Start pre-download snippet above to fetch them upfront.

## Benchmark Dashboard Notebook

After running benchmarks, open the notebook dashboard:

```bash
.venv/bin/python -m notebook notebooks/benchmark_dashboard.ipynb
```

The notebook loads runs from `benchmarks/<timestamp>/` and visualizes:

- Per-model duration and utilization
- GPU power and telemetry trends
- Aggregate efficiency metrics
- Stream FPS/image-size stats (when `samples_pipeline.csv` exists)

## Streaming Benchmark (Camera Simulation)

Run a short smoke test:

```bash
XDG_CONFIG_HOME="$(pwd)/.config" .venv/bin/python stream_benchmark.py \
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
XDG_CONFIG_HOME="$(pwd)/.config" .venv/bin/python stream_benchmark.py \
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
