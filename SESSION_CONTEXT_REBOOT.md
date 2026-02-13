Reboot Resume Context (Jetson Orin / cv-yolo-benchmark)

Date: 2026-02-12
Repo: /home/amd-user/src/cv-yolo-benchmark

Current state summary
- CUDA/Torch is configured and detected in pipenv env.
- 480p/15fps videos were created in:
  - videos_480p15/
  - videos_480p15_one/ (single-video symlink set)
- stream_benchmark.py was updated to:
  - support `--tasks` (detect/classify/pose subsets)
  - use Jetson `tegrastats` fallback for GPU util/power telemetry
  - include single-task sync path optimization
- Notebook updated:
  - notebooks/benchmark_dashboard.ipynb
  - supports benchmark base selection and event-aware KPI filtering.

Why we are rebooting
- Recent detect-only runs started failing with CUDA allocator/OOM during model setup.
- Symptom: dashboard shows only `source` rows because inference process exits early.

Recent failing run IDs (detect-only, 60s attempts)
- benchmarks/20260212_190223
- benchmarks/20260212_190329
- benchmarks/20260212_190848
- benchmarks/20260212_191005

Last known good detect-only baseline (single video, 480p15)
- benchmarks_480p15_one_matrix/20260212_182908

After reboot: first command to run
```bash
cd /home/amd-user/src/cv-yolo-benchmark
XDG_CONFIG_HOME="$(pwd)/.config" PIPENV_VENV_IN_PROJECT=1 pipenv run python stream_benchmark.py \
  --sources videos_480p15_one \
  --duration-sec 60 \
  --target-fps 8 \
  --queue-size 32 \
  --max-latency-ms 5000 \
  --sample-interval 0.5 \
  --output-dir benchmarks \
  --tasks detect \
  --model-sync \
  --no-progress
```

If stable, step up to target-fps 15.
