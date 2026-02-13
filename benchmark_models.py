#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import json
import os
import pathlib
import subprocess
import threading
import time
from typing import Dict, List, Optional

import psutil


def run_cmd(cmd: List[str], timeout: float = 3.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )


def read_battery() -> Dict[str, Optional[float]]:
    b = psutil.sensors_battery()
    if b is None:
        return {"battery_percent": None, "battery_plugged": None}
    return {"battery_percent": float(b.percent), "battery_plugged": bool(b.power_plugged)}


def read_gpu(index: str = "0") -> Dict[str, Optional[float]]:
    # Query per-GPU metrics from nvidia-smi. Returns None values if unavailable.
    query = "utilization.gpu,utilization.memory,power.draw,memory.used,memory.total"
    cmd = [
        "nvidia-smi",
        f"--id={index}",
        f"--query-gpu={query}",
        "--format=csv,noheader,nounits",
    ]
    try:
        p = run_cmd(cmd, timeout=2.0)
    except Exception:
        return {
            "gpu_util_percent": None,
            "gpu_mem_util_percent": None,
            "gpu_power_w": None,
            "gpu_mem_used_mb": None,
            "gpu_mem_total_mb": None,
        }
    if p.returncode != 0 or not p.stdout.strip():
        return {
            "gpu_util_percent": None,
            "gpu_mem_util_percent": None,
            "gpu_power_w": None,
            "gpu_mem_used_mb": None,
            "gpu_mem_total_mb": None,
        }
    parts = [x.strip() for x in p.stdout.strip().split(",")]
    vals: List[Optional[float]] = []
    for x in parts[:5]:
        if x in ("N/A", "[N/A]", ""):
            vals.append(None)
        else:
            try:
                vals.append(float(x))
            except ValueError:
                vals.append(None)
    while len(vals) < 5:
        vals.append(None)
    return {
        "gpu_util_percent": vals[0],
        "gpu_mem_util_percent": vals[1],
        "gpu_power_w": vals[2],
        "gpu_mem_used_mb": vals[3],
        "gpu_mem_total_mb": vals[4],
    }


def process_tree_stats(root: psutil.Process) -> Dict[str, float]:
    procs = [root]
    try:
        procs.extend(root.children(recursive=True))
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    cpu_sum = 0.0
    rss_sum = 0
    for p in procs:
        try:
            cpu_sum += p.cpu_percent(interval=None)
            rss_sum += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return {"proc_cpu_percent": cpu_sum, "proc_rss_mb": rss_sum / (1024 * 1024)}


def summarize(rows: List[Dict[str, object]], key: str) -> Dict[str, Optional[float]]:
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    if not vals:
        return {"avg": None, "max": None, "min": None}
    return {"avg": sum(vals) / len(vals), "max": max(vals), "min": min(vals)}


def sample_phase(
    phase: str,
    cmd: List[str],
    env: Dict[str, str],
    interval: float,
    gpu_index: str,
    out_dir: pathlib.Path,
) -> Dict[str, object]:
    start_iso = dt.datetime.now().isoformat(timespec="seconds")
    start_t = time.time()
    proc = subprocess.Popen(cmd, env=env)
    ps_proc = psutil.Process(proc.pid)

    # Prime per-process cpu counters.
    ps_proc.cpu_percent(interval=None)
    try:
        for c in ps_proc.children(recursive=True):
            c.cpu_percent(interval=None)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass

    rows: List[Dict[str, object]] = []
    stop_flag = threading.Event()

    def poller() -> None:
        while not stop_flag.is_set():
            now = time.time()
            sys_cpu = psutil.cpu_percent(interval=None)
            vm = psutil.virtual_memory()
            b = read_battery()
            g = read_gpu(gpu_index)
            pstats = process_tree_stats(ps_proc)
            rows.append(
                {
                    "timestamp": dt.datetime.now().isoformat(timespec="milliseconds"),
                    "phase": phase,
                    "elapsed_s": round(now - start_t, 3),
                    "cpu_percent_system": sys_cpu,
                    "ram_percent_system": vm.percent,
                    "ram_used_gb_system": vm.used / (1024**3),
                    "proc_cpu_percent": pstats["proc_cpu_percent"],
                    "proc_rss_mb": pstats["proc_rss_mb"],
                    "gpu_util_percent": g["gpu_util_percent"],
                    "gpu_mem_util_percent": g["gpu_mem_util_percent"],
                    "gpu_power_w": g["gpu_power_w"],
                    "gpu_mem_used_mb": g["gpu_mem_used_mb"],
                    "battery_percent": b["battery_percent"],
                    "battery_plugged": b["battery_plugged"],
                }
            )
            stop_flag.wait(interval)

    t = threading.Thread(target=poller, daemon=True)
    t.start()
    return_code = proc.wait()
    stop_flag.set()
    t.join(timeout=2.0)
    end_t = time.time()

    phase_csv = out_dir / f"{phase}_samples.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with phase_csv.open("w", newline="") as f:
        if fieldnames:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    battery_start = rows[0]["battery_percent"] if rows else None
    battery_end = rows[-1]["battery_percent"] if rows else None
    battery_drop = None
    if battery_start is not None and battery_end is not None:
        battery_drop = float(battery_start) - float(battery_end)

    return {
        "phase": phase,
        "command": " ".join(cmd),
        "start_time": start_iso,
        "duration_s": round(end_t - start_t, 3),
        "return_code": return_code,
        "samples": len(rows),
        "cpu_percent_system": summarize(rows, "cpu_percent_system"),
        "proc_cpu_percent": summarize(rows, "proc_cpu_percent"),
        "ram_percent_system": summarize(rows, "ram_percent_system"),
        "proc_rss_mb": summarize(rows, "proc_rss_mb"),
        "gpu_util_percent": summarize(rows, "gpu_util_percent"),
        "gpu_mem_util_percent": summarize(rows, "gpu_mem_util_percent"),
        "gpu_power_w": summarize(rows, "gpu_power_w"),
        "gpu_mem_used_mb": summarize(rows, "gpu_mem_used_mb"),
        "battery_drop_percent_points": battery_drop,
        "samples_csv": str(phase_csv),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark YOLO runs for CPU/GPU/power.")
    parser.add_argument("--source", default="videos", help="Input videos directory.")
    parser.add_argument("--runs-root", default="runs", help="Ultralytics runs root directory.")
    parser.add_argument("--output-dir", default="benchmarks", help="Benchmark output root.")
    parser.add_argument("--interval", type=float, default=0.5, help="Sampling interval seconds.")
    parser.add_argument("--gpu-index", default="0", help="GPU index for nvidia-smi query.")
    args = parser.parse_args()

    cwd = pathlib.Path.cwd()
    yolo_bin = cwd / ".venv" / "bin" / "yolo"
    if not yolo_bin.exists():
        print(f"Error: {yolo_bin} not found.")
        return 1
    source = cwd / args.source
    if not source.exists():
        print(f"Error: source path not found: {source}")
        return 1

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = cwd / args.output_dir / ts
    out_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["XDG_CONFIG_HOME"] = str(cwd / ".config")

    phases = [
        (
            "detect",
            [
                str(yolo_bin),
                "detect",
                "predict",
                "model=yolo11n.pt",
                f"source={args.source}",
                f"project={args.runs_root}",
                "name=detect_yolo11n",
                "exist_ok=True",
            ],
        ),
        (
            "classify",
            [
                str(yolo_bin),
                "classify",
                "predict",
                "model=yolo11n-cls.pt",
                f"source={args.source}",
                f"project={args.runs_root}",
                "name=classify_yolo11n",
                "exist_ok=True",
            ],
        ),
        (
            "pose",
            [
                str(yolo_bin),
                "pose",
                "predict",
                "model=yolo11n-pose.pt",
                f"source={args.source}",
                f"project={args.runs_root}",
                "name=pose_yolo11n",
                "exist_ok=True",
            ],
        ),
    ]

    all_summaries: List[Dict[str, object]] = []
    for name, cmd in phases:
        print(f"[benchmark] running {name} ...")
        summary = sample_phase(
            phase=name,
            cmd=cmd,
            env=env,
            interval=args.interval,
            gpu_index=args.gpu_index,
            out_dir=out_dir,
        )
        all_summaries.append(summary)
        if summary["return_code"] != 0:
            print(f"[benchmark] phase {name} failed with code {summary['return_code']}")
            break

    summary_json = out_dir / "summary.json"
    summary_txt = out_dir / "summary.txt"
    payload = {
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "settings": {
            "source": args.source,
            "runs_root": args.runs_root,
            "interval": args.interval,
            "gpu_index": args.gpu_index,
        },
        "phases": all_summaries,
    }
    summary_json.write_text(json.dumps(payload, indent=2))

    lines = []
    lines.append(f"Benchmark output: {out_dir}")
    for s in all_summaries:
        lines.append("")
        lines.append(f"[{s['phase']}] duration={s['duration_s']}s samples={s['samples']} rc={s['return_code']}")
        lines.append(
            f"  CPU sys avg/max: {s['cpu_percent_system']['avg']} / {s['cpu_percent_system']['max']}"
        )
        lines.append(f"  CPU proc avg/max: {s['proc_cpu_percent']['avg']} / {s['proc_cpu_percent']['max']}")
        lines.append(f"  GPU util avg/max: {s['gpu_util_percent']['avg']} / {s['gpu_util_percent']['max']}")
        lines.append(f"  GPU power avg/max (W): {s['gpu_power_w']['avg']} / {s['gpu_power_w']['max']}")
        lines.append(f"  Samples CSV: {s['samples_csv']}")
    summary_txt.write_text("\n".join(lines) + "\n")

    print(f"[benchmark] done: {summary_json}")
    print(f"[benchmark] done: {summary_txt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
