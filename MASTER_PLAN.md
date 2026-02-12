# In-Cabin CV Streaming Benchmark Master Plan

## Goals

Build a realistic benchmark that simulates live camera streams from local videos, runs `detect`, `classify`, and `pose` concurrently, and reports system/model performance with fused outputs.

## Agreed Principles

- Avoid Python GIL bottlenecks in hot paths by using a **multi-process pipeline**.
- Keep all three models in **one inference process** to avoid redundant model loads and excess IPC overhead.
- Preserve real-time behavior with bounded queues and frame-drop policy under backpressure.

## Architecture

### Process Topology

1. `stream_source_process`:
   - Reads all input videos in loop mode (camera simulation).
   - Emits frames with metadata to the inference process.
2. `inference_process`:
   - Loads `yolo11x.pt`, `yolo11x-cls.pt`, `yolo11x-pose.pt` once.
   - Runs all three tasks concurrently per incoming frame.
   - Produces per-model outputs and fused per-frame result.
3. `writer_process`:
   - Renders per-camera fused overlays to output video files.
   - Builds a global grid/tiled output video from all camera streams.
4. `metrics_process`:
   - Samples CPU, RAM, GPU util, GPU memory, GPU power on interval.
   - Collects pipeline stats (FPS, queue depth, drops, lag).

### Data Flow

1. Source emits frame packet:
   - `camera_id`, `frame_id`, `ts_capture`, `image`, `orig_width`, `orig_height`, `source_fps`
2. Inference runs detect/classify/pose and emits:
   - model outputs keyed by `(camera_id, frame_id)`
3. Fusion stage joins model outputs:
   - unified result for `(camera_id, frame_id)`
4. Writer overlays fused data:
   - per-camera fused video
   - global grid video
5. Logger writes benchmark/telemetry artifacts.

## Fusion Spec

For each `(camera_id, frame_id)` create a fused record:

- Metadata: camera/frame/time/image size.
- Detection: boxes/classes/conf.
- Classification: top-k labels/probs.
- Pose: keypoints/person instances.
- Derived fields (initial):
  - `num_people`
  - `phone_detected`
  - `top_class`
- Missing model output policy:
  - include `null` for missing section after timeout,
  - do not block stream.

## Performance Metrics

### System Metrics (sampled)

- CPU percent (system)
- RAM percent/used
- GPU util percent
- GPU memory util/used
- GPU power draw (W)
- Battery fields if available

### Pipeline Metrics

- `ingest_fps` per camera
- `processed_fps` per model and per camera
- End-to-end fused FPS per camera
- Queue depth over time
- Frame drop count/rate
- Processing latency (capture -> fused output)
- Observed image size stats (`avg/max width/height`)

## Output Artifacts

Create `benchmarks/<timestamp>/` containing:

- `summary.json`
- `summary.txt`
- `samples_system.csv`
- `samples_pipeline.csv`
- `fused_results.jsonl`
- `events.jsonl` (optional, rule flags)
- `videos/`
  - `camera_<id>_fused.mp4` (one per camera)
  - `grid_all_cameras.mp4`

## Backpressure and Reliability

- Use bounded queues between processes.
- Default drop policy: **drop oldest** when queue is full.
- Track drops explicitly in pipeline metrics.
- Graceful shutdown with sentinel messages and timeout joins.

## CLI Plan

Create `stream_benchmark.py` with:

- `--sources videos`
- `--duration-sec 300`
- `--target-fps 15` (or native FPS mode)
- `--sample-interval 0.5`
- `--queue-size 64`
- `--save-viz true|false`
- `--grid-layout auto|RxC`
- `--output-dir benchmarks`

## Implementation Phases

1. Build streaming source + metadata schema + looped playback.
2. Build single-process multi-model inference + per-frame fusion.
3. Build writer for per-camera fused videos.
4. Add global grid composer and output video.
5. Add full metrics pipeline and artifact writer.
6. Add CLI/config and reproducible run manifest.
7. Run smoke test (60s), then full run (300s), review summary.

## Validation Checklist

- All three models run concurrently in benchmark mode.
- Fused records exist for all cameras with stable frame IDs.
- Per-camera videos and grid video are generated.
- Metrics include CPU/GPU/power + observed FPS + image size.
- Report clearly shows throughput, drops, and power per phase/run.

## Open Defaults to Confirm Before Full Run

- Benchmark duration: default `300s`.
- Stream rate: default `target-fps=15` (or native).
- Output rendering: enable by default for realism, with `--save-viz false` option for pure throughput mode.
