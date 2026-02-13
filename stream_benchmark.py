#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import json
import math
import os
import queue
import re
import subprocess
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import psutil
try:
    from rich.console import Console
    from rich.progress import (
        BarColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )

    RICH_AVAILABLE = True
except Exception:
    RICH_AVAILABLE = False


def now_iso() -> str:
    return dt.datetime.now().isoformat(timespec="milliseconds")


def safe_queue_size(q: Any) -> Optional[int]:
    if not hasattr(q, "qsize"):
        return None
    try:
        return int(q.qsize())
    except Exception:
        return None


def put_with_drop_oldest(q: Any, item: Any) -> Tuple[bool, bool]:
    """Try non-blocking put; on full, evict one oldest item and retry."""
    try:
        q.put_nowait(item)
        return True, False
    except queue.Full:
        pass

    evicted = False
    try:
        old = q.get_nowait()
        if old is not None:
            evicted = True
        else:
            # Preserve sentinel when possible.
            try:
                q.put_nowait(old)
            except Exception:
                pass
    except queue.Empty:
        pass

    try:
        q.put_nowait(item)
        return True, evicted
    except queue.Full:
        return False, evicted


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
        p = None
    if p is None or p.returncode != 0 or not p.stdout.strip():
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
    gpu = {
        "gpu_util_percent": vals[0],
        "gpu_mem_util_percent": vals[1],
        "gpu_power_w": vals[2],
        "gpu_mem_used_mb": vals[3],
        "gpu_mem_total_mb": vals[4],
    }
    if gpu["gpu_util_percent"] is not None or gpu["gpu_power_w"] is not None:
        return gpu

    # Jetson fallback: parse tegrastats when nvidia-smi fields are unavailable.
    try:
        p2 = run_cmd(["bash", "-lc", "timeout 2s tegrastats --interval 1000"], timeout=3.0)
    except Exception:
        p2 = None
    if p2 is None:
        return gpu

    text = (p2.stdout or "") + "\n" + (p2.stderr or "")
    line = ""
    for ln in reversed(text.splitlines()):
        if ln.strip():
            line = ln.strip()
            break
    if not line:
        return gpu

    m_util = re.search(r"GR3D_FREQ\s+(\d+)%", line)
    if m_util:
        gpu["gpu_util_percent"] = float(m_util.group(1))

    # Prefer GPU-associated rails if present.
    for rail in ["VDD_CPU_GPU_CV", "POM_5V_GPU", "VDD_GPU_SOC", "VDD_GPU"]:
        m_power = re.search(rf"{rail}\s+(\d+)mW(?:/\d+mW)?", line)
        if m_power:
            gpu["gpu_power_w"] = float(m_power.group(1)) / 1000.0
            break

    return gpu


def annotate_frame(frame: np.ndarray, fused: Dict[str, Any]) -> np.ndarray:
    out = frame.copy()
    det = fused.get("detect", {})
    pose = fused.get("pose", {})
    cls = fused.get("classify", {})
    derived = fused.get("derived", {})

    for item in det.get("detections", []):
        x1, y1, x2, y2 = [int(v) for v in item["xyxy"]]
        conf = float(item["conf"])
        label = item["label"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 210, 0), 2)
        cv2.putText(
            out,
            f"{label} {conf:.2f}",
            (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 210, 0),
            1,
            cv2.LINE_AA,
        )

    # COCO skeleton edges for 17-keypoint human pose.
    edges = [
        (5, 7),
        (7, 9),
        (6, 8),
        (8, 10),
        (5, 6),
        (5, 11),
        (6, 12),
        (11, 12),
        (11, 13),
        (13, 15),
        (12, 14),
        (14, 16),
    ]
    for person in pose.get("people", []):
        kps = person.get("keypoints", [])
        for kp in kps:
            x, y, conf = kp
            if conf >= 0.25:
                cv2.circle(out, (int(x), int(y)), 2, (255, 170, 0), -1)
        for a, b in edges:
            if a < len(kps) and b < len(kps):
                xa, ya, ca = kps[a]
                xb, yb, cb = kps[b]
                if ca >= 0.25 and cb >= 0.25:
                    cv2.line(out, (int(xa), int(ya)), (int(xb), int(yb)), (255, 170, 0), 2)

    cls_text = cls.get("top1_label", "n/a")
    cls_conf = cls.get("top1_conf", 0.0)
    phone = "yes" if derived.get("phone_detected") else "no"
    ppl = derived.get("num_people", 0)
    overlay = [
        f"cam={fused['camera_id']} frame={fused['frame_id']}",
        f"class={cls_text} ({cls_conf:.2f})",
        f"people={ppl} phone={phone}",
        f"size={fused['image_width']}x{fused['image_height']}",
    ]
    y = 24
    for line in overlay:
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 240, 255), 2, cv2.LINE_AA)
        y += 24
    return out


def extract_detect(result: Any, names: Dict[int, str]) -> Dict[str, Any]:
    detections: List[Dict[str, Any]] = []
    boxes = result.boxes
    if boxes is not None and len(boxes) > 0:
        for b in boxes:
            xyxy = b.xyxy[0].tolist()
            conf = float(b.conf[0].item()) if hasattr(b.conf[0], "item") else float(b.conf[0])
            cls_id = int(b.cls[0].item()) if hasattr(b.cls[0], "item") else int(b.cls[0])
            detections.append(
                {
                    "xyxy": [round(float(v), 2) for v in xyxy],
                    "conf": round(conf, 4),
                    "class_id": cls_id,
                    "label": names.get(cls_id, str(cls_id)),
                }
            )
    return {"detections": detections}


def extract_classify(result: Any, names: Dict[int, str]) -> Dict[str, Any]:
    probs = result.probs
    if probs is None:
        return {"top1_label": "n/a", "top1_conf": 0.0, "top5": []}
    top1_id = int(probs.top1)
    top1_conf = float(probs.top1conf)
    top5_ids = [int(x) for x in probs.top5]
    top5_conf = [float(x) for x in probs.top5conf]
    top5 = []
    for i, c in zip(top5_ids, top5_conf):
        top5.append({"class_id": i, "label": names.get(i, str(i)), "conf": round(c, 4)})
    return {
        "top1_label": names.get(top1_id, str(top1_id)),
        "top1_conf": round(top1_conf, 4),
        "top5": top5,
    }


def extract_pose(result: Any) -> Dict[str, Any]:
    people: List[Dict[str, Any]] = []
    kps = result.keypoints
    if kps is not None and kps.xy is not None:
        xy = kps.xy.cpu().numpy() if hasattr(kps.xy, "cpu") else kps.xy
        conf = None
        if getattr(kps, "conf", None) is not None:
            conf = kps.conf.cpu().numpy() if hasattr(kps.conf, "cpu") else kps.conf
        for pidx in range(len(xy)):
            pts = []
            for kidx in range(len(xy[pidx])):
                x = float(xy[pidx][kidx][0])
                y = float(xy[pidx][kidx][1])
                c = float(conf[pidx][kidx]) if conf is not None else 1.0
                pts.append([round(x, 2), round(y, 2), round(c, 4)])
            people.append({"person_id": pidx, "keypoints": pts})
    return {"people": people}


def source_process(
    source_files: List[str],
    frame_queues: List[Any],
    metrics_queue: Any,
    stop_event: Any,
    target_fps: float,
) -> None:
    caps: Dict[str, cv2.VideoCapture] = {}
    cam_ids = [Path(s).stem for s in source_files]
    source_state: Dict[str, Dict[str, Any]] = {}
    default_period = 1.0 / (target_fps if target_fps > 0 else 15.0)

    for source_file, cam_id in zip(source_files, cam_ids):
        cap = cv2.VideoCapture(source_file)
        caps[cam_id] = cap
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        src_fps = float(src_fps) if src_fps and src_fps > 0 else 15.0
        period = (1.0 / src_fps) if target_fps <= 0 else default_period
        advance_per_emit = 1.0 if target_fps <= 0 else max(0.01, src_fps / target_fps)
        source_state[cam_id] = {
            "file": source_file,
            "frame_id": 0,
            "next_capture_t": time.time(),
            "period": period,
            "source_fps": src_fps,
            "advance_per_emit": advance_per_emit,
            "advance_accum": 0.0,
            "last_frame": None,
            "emitted_sec": 0,
            "dropped_sec": 0,
            "total_dropped": 0,
            "queue_evict_sec": 0,
            "queue_evict_total": 0,
        }

    last_metrics_t = time.time()
    try:
        while not stop_event.is_set():
            now = time.time()
            for idx, cam_id in enumerate(cam_ids):
                state = source_state[cam_id]
                if now < state["next_capture_t"]:
                    continue

                cap = caps[cam_id]
                # Time-correct source sampling:
                # advance source timeline by src_fps/target_fps frames per emitted packet.
                state["advance_accum"] += state["advance_per_emit"]
                frames_to_advance = int(state["advance_accum"])
                state["advance_accum"] -= frames_to_advance

                frame = None
                if frames_to_advance <= 0 and state["last_frame"] is not None:
                    frame = state["last_frame"]
                else:
                    steps = max(1, frames_to_advance)
                    for _ in range(steps):
                        ok, cand = cap.read()
                        if not ok or cand is None:
                            cap.release()
                            cap = cv2.VideoCapture(state["file"])
                            caps[cam_id] = cap
                            ok, cand = cap.read()
                            if not ok or cand is None:
                                cand = None
                                break
                        frame = cand
                    if frame is None:
                        state["next_capture_t"] = now + state["period"]
                        continue
                    state["last_frame"] = frame

                h, w = frame.shape[:2]
                packet = {
                    "camera_id": cam_id,
                    "frame_id": state["frame_id"],
                    "ts_capture": now,
                    "frame": frame,
                    "image_width": int(w),
                    "image_height": int(h),
                    "source_fps": state["source_fps"],
                    "source_file": state["file"],
                }

                inserted, evicted = put_with_drop_oldest(frame_queues[idx], packet)
                if inserted:
                    state["frame_id"] += 1
                    state["emitted_sec"] += 1
                    if evicted:
                        state["queue_evict_sec"] += 1
                        state["queue_evict_total"] += 1
                else:
                    state["dropped_sec"] += 1
                    state["total_dropped"] += 1
                state["next_capture_t"] = max(state["next_capture_t"] + state["period"], now + 0.001)

            if now - last_metrics_t >= 1.0:
                depths = [safe_queue_size(q) or 0 for q in frame_queues]
                qsize = sum(depths)
                qmax = max(depths) if depths else 0
                for cam_id in cam_ids:
                    st = source_state[cam_id]
                    metrics_queue.put(
                        {
                            "timestamp": now_iso(),
                            "event": "source_fps",
                            "camera_id": cam_id,
                            "model": "source",
                            "observed_fps": st["emitted_sec"],
                            "drop_count_sec": st["dropped_sec"],
                            "drop_count_total": st["total_dropped"],
                            "queue_evict_sec": st["queue_evict_sec"],
                            "queue_evict_total": st["queue_evict_total"],
                            "queue_depth": qsize,
                            "queue_depth_max": qmax,
                            "image_width": None,
                            "image_height": None,
                            "latency_ms": None,
                        }
                    )
                    st["emitted_sec"] = 0
                    st["dropped_sec"] = 0
                    st["queue_evict_sec"] = 0
                last_metrics_t = now

            time.sleep(0.001)
    finally:
        for cap in caps.values():
            cap.release()
        for q in frame_queues:
            try:
                q.put(None, timeout=1.0)
            except Exception:
                pass


def run_single_model(model: Any, task: str, frame: np.ndarray) -> Dict[str, Any]:
    t0 = time.time()
    result = model.predict(source=frame, verbose=False)[0]
    infer_ms = (time.time() - t0) * 1000.0
    if task == "detect":
        names = model.names if hasattr(model, "names") else {}
        payload = extract_detect(result, names)
    elif task == "classify":
        names = model.names if hasattr(model, "names") else {}
        payload = extract_classify(result, names)
    elif task == "pose":
        payload = extract_pose(result)
    else:
        payload = {}
    return {"task": task, "payload": payload, "inference_ms": infer_ms}


def inference_process(
    frame_queues: List[Any],
    camera_ids: List[str],
    writer_queue: Any,
    metrics_queue: Any,
    stop_event: Any,
    output_dir: str,
    max_latency_ms: float,
    model_parallel: bool,
    detect_model: str,
    classify_model: str,
    pose_model: str,
    enabled_tasks: List[str],
) -> None:
    from ultralytics import YOLO

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fused_path = out_dir / "fused_results.jsonl"

    model_paths = {
        "detect": detect_model,
        "classify": classify_model,
        "pose": pose_model,
    }
    model_tasks = tuple(t for t in enabled_tasks if t in model_paths)
    models = {task: YOLO(model_paths[task]) for task in model_tasks}
    model_fps: Dict[Tuple[str, str], Deque[float]] = defaultdict(lambda: deque(maxlen=30))
    fused_fps: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=30))
    stale_drop_total: Dict[str, int] = defaultdict(int)
    inflight_drop_total: Dict[str, int] = defaultdict(int)
    writer_drop_total: Dict[str, int] = defaultdict(int)
    ingress_overwrite_total: Dict[str, int] = defaultdict(int)
    closed_cams: Dict[str, bool] = {c: False for c in camera_ids}
    pending_by_cam: Dict[str, Optional[Dict[str, Any]]] = {c: None for c in camera_ids}
    rr_index = 0

    with ThreadPoolExecutor(max_workers=max(1, len(model_tasks))) as pool, fused_path.open("w") as fused_file:
        task_queues: Dict[str, queue.Queue] = {}
        result_queue: Optional[queue.Queue] = None
        worker_stop: Optional[threading.Event] = None
        workers: List[threading.Thread] = []
        inflight_by_cam: Dict[str, int] = defaultdict(int)
        pending_results: Dict[Tuple[str, int], Dict[str, Any]] = {}
        max_inflight_per_cam = 2

        if model_parallel:
            task_queues = {task: queue.Queue(maxsize=8) for task in model_tasks}
            result_queue = queue.Queue(maxsize=256)
            worker_stop = threading.Event()

            def model_worker(task: str, model: Any) -> None:
                assert result_queue is not None
                while not stop_event.is_set() and not worker_stop.is_set():
                    try:
                        job = task_queues[task].get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if job is None:
                        break
                    frame = job["frame"]
                    res = run_single_model(model, task, frame)
                    out = {
                        "camera_id": job["camera_id"],
                        "frame_id": job["frame_id"],
                        "task": task,
                        "result": res,
                        "image_width": job["image_width"],
                        "image_height": job["image_height"],
                    }
                    put_with_drop_oldest(result_queue, out)

            for task in model_tasks:
                th = threading.Thread(target=model_worker, args=(task, models[task]), daemon=True)
                th.start()
                workers.append(th)

        def drain_parallel_results() -> None:
            if not model_parallel or result_queue is None:
                return
            while True:
                try:
                    out = result_queue.get_nowait()
                except queue.Empty:
                    break
                out_key = (out["camera_id"], int(out["frame_id"]))
                rec = pending_results.get(out_key)
                if rec is None:
                    continue
                task = out["task"]
                res = out["result"]
                rec["results"][task] = res

                model_fps[(out["camera_id"], task)].append(time.time())
                fps = 0.0
                dq = model_fps[(out["camera_id"], task)]
                if len(dq) >= 2:
                    fps = (len(dq) - 1) / max(1e-6, dq[-1] - dq[0])
                metrics_queue.put(
                    {
                        "timestamp": now_iso(),
                        "event": "model_fps",
                        "camera_id": out["camera_id"],
                        "model": task,
                        "observed_fps": round(fps, 3),
                        "drop_count_sec": None,
                        "drop_count_total": None,
                        "queue_depth": None,
                        "image_width": int(out["image_width"]),
                        "image_height": int(out["image_height"]),
                        "latency_ms": round(res["inference_ms"], 3),
                    }
                )

                if len(rec["results"]) < len(model_tasks):
                    continue

                cam = rec["camera_id"]
                fid = rec["frame_id"]
                ts = rec["ts_capture"]
                frame = rec["frame"]
                ih = rec["image_height"]
                iw = rec["image_width"]
                task_results = rec["results"]
                detect_payload = task_results.get("detect", {}).get("payload", {})
                classify_payload = task_results.get("classify", {}).get("payload", {})
                pose_payload = task_results.get("pose", {}).get("payload", {})
                detections = detect_payload.get("detections", [])
                people = pose_payload.get("people", [])
                phone_detected = any(d.get("label") == "cell phone" for d in detections)
                fused = {
                    "timestamp": now_iso(),
                    "camera_id": cam,
                    "frame_id": fid,
                    "ts_capture": ts,
                    "image_width": int(iw),
                    "image_height": int(ih),
                    "detect": detect_payload,
                    "classify": classify_payload,
                    "pose": pose_payload,
                    "derived": {
                        "num_people": len(people),
                        "phone_detected": phone_detected,
                        "top_class": classify_payload.get("top1_label"),
                    },
                    "timing_ms": {k: round(v["inference_ms"], 3) for k, v in task_results.items()},
                }
                fused_file.write(json.dumps(fused) + "\n")

                ann = annotate_frame(frame, fused)
                writer_packet = {
                    "camera_id": cam,
                    "frame_id": fid,
                    "frame": ann,
                    "ts_capture": ts,
                }
                inserted, _ = put_with_drop_oldest(writer_queue, writer_packet)
                if not inserted:
                    writer_drop_total[cam] += 1
                    metrics_queue.put(
                        {
                            "timestamp": now_iso(),
                            "event": "writer_drop",
                            "camera_id": cam,
                            "model": "writer",
                            "observed_fps": None,
                            "drop_count_sec": 1,
                            "drop_count_total": writer_drop_total[cam],
                            "queue_depth": safe_queue_size(writer_queue),
                            "image_width": int(iw),
                            "image_height": int(ih),
                            "latency_ms": None,
                        }
                    )

                fused_fps[cam].append(time.time())
                dqf = fused_fps[cam]
                fused_rate = 0.0
                if len(dqf) >= 2:
                    fused_rate = (len(dqf) - 1) / max(1e-6, dqf[-1] - dqf[0])
                metrics_queue.put(
                    {
                        "timestamp": now_iso(),
                        "event": "fused_fps",
                        "camera_id": cam,
                        "model": "fused",
                        "observed_fps": round(fused_rate, 3),
                        "drop_count_sec": None,
                        "drop_count_total": None,
                        "queue_depth": None,
                        "image_width": int(iw),
                        "image_height": int(ih),
                        "latency_ms": round((time.time() - ts) * 1000.0, 3),
                    }
                )
                pending_results.pop((cam, fid), None)
                inflight_by_cam[cam] = max(0, inflight_by_cam[cam] - 1)

            # Purge stale incomplete fused records to keep bounded latency.
            expired: List[Tuple[str, int]] = []
            t_now = time.time()
            for k, rec in pending_results.items():
                age = (t_now - float(rec["ts_capture"])) * 1000.0
                if age > max_latency_ms:
                    expired.append(k)
                    cam = rec["camera_id"]
                    stale_drop_total[cam] += 1
                    metrics_queue.put(
                        {
                            "timestamp": now_iso(),
                            "event": "stale_drop",
                            "camera_id": cam,
                            "model": "fused",
                            "observed_fps": None,
                            "drop_count_sec": 1,
                            "drop_count_total": stale_drop_total[cam],
                            "queue_depth": sum((safe_queue_size(x) or 0) for x in frame_queues),
                            "image_width": int(rec["image_width"]),
                            "image_height": int(rec["image_height"]),
                            "latency_ms": round(age, 3),
                        }
                    )
            for k in expired:
                cam = pending_results[k]["camera_id"]
                pending_results.pop(k, None)
                inflight_by_cam[cam] = max(0, inflight_by_cam[cam] - 1)

        while not stop_event.is_set():
            # Ingest latest frame per camera from its own queue.
            for idx, cam_id in enumerate(camera_ids):
                if closed_cams.get(cam_id, False):
                    continue
                q = frame_queues[idx]
                local_over = 0
                while True:
                    try:
                        pkt = q.get_nowait()
                    except queue.Empty:
                        break
                    if pkt is None:
                        closed_cams[cam_id] = True
                        break
                    if pending_by_cam[cam_id] is not None:
                        local_over += 1
                    pending_by_cam[cam_id] = pkt

                if local_over > 0:
                    ingress_overwrite_total[cam_id] += local_over
                    p = pending_by_cam[cam_id]
                    metrics_queue.put(
                        {
                            "timestamp": now_iso(),
                            "event": "ingress_overwrite",
                            "camera_id": cam_id,
                            "model": "source",
                            "observed_fps": None,
                            "drop_count_sec": local_over,
                            "drop_count_total": ingress_overwrite_total[cam_id],
                            "queue_depth": sum((safe_queue_size(x) or 0) for x in frame_queues),
                            "image_width": int(p["image_width"]) if p is not None else None,
                            "image_height": int(p["image_height"]) if p is not None else None,
                            "latency_ms": None,
                        }
                    )

            selected: Optional[Dict[str, Any]] = None
            n = len(camera_ids)
            for off in range(n):
                idx = (rr_index + off) % n
                cam_id = camera_ids[idx]
                if closed_cams.get(cam_id, False):
                    continue
                pkt = pending_by_cam.get(cam_id)
                if pkt is None:
                    continue
                selected = pkt
                pending_by_cam[cam_id] = None
                rr_index = (idx + 1) % n
                break

            if selected is None:
                drain_parallel_results()
                if all(closed_cams.values()) and (not pending_results):
                    break
                # Opportunistically block for one packet from the next RR camera.
                cam_try = camera_ids[rr_index % len(camera_ids)]
                if not closed_cams.get(cam_try, False):
                    try:
                        pkt = frame_queues[rr_index % len(frame_queues)].get(timeout=0.05)
                        if pkt is None:
                            closed_cams[cam_try] = True
                        else:
                            pending_by_cam[cam_try] = pkt
                    except queue.Empty:
                        pass
                time.sleep(0.001)
                continue

            frame = selected["frame"]
            camera_id = selected["camera_id"]
            frame_id = selected["frame_id"]
            ts_capture = float(selected["ts_capture"])
            age_ms = (time.time() - ts_capture) * 1000.0
            if age_ms > max_latency_ms:
                stale_drop_total[camera_id] += 1
                metrics_queue.put(
                    {
                        "timestamp": now_iso(),
                        "event": "stale_drop",
                        "camera_id": camera_id,
                        "model": "fused",
                        "observed_fps": None,
                        "drop_count_sec": 1,
                        "drop_count_total": stale_drop_total[camera_id],
                        "queue_depth": sum((safe_queue_size(x) or 0) for x in frame_queues),
                        "image_width": int(frame.shape[1]),
                        "image_height": int(frame.shape[0]),
                        "latency_ms": round(age_ms, 3),
                    }
                )
                continue
            h, w = frame.shape[:2]

            if not model_parallel:
                task_results: Dict[str, Dict[str, Any]] = {}
                if len(models) == 1:
                    # Single-task sync mode: run directly to avoid thread-pool predictor churn.
                    task, model = next(iter(models.items()))
                    res = run_single_model(model, task, frame)
                    task_results[task] = res
                    model_fps[(camera_id, task)].append(time.time())
                    fps = 0.0
                    dq = model_fps[(camera_id, task)]
                    if len(dq) >= 2:
                        fps = (len(dq) - 1) / max(1e-6, dq[-1] - dq[0])
                    metrics_queue.put(
                        {
                            "timestamp": now_iso(),
                            "event": "model_fps",
                            "camera_id": camera_id,
                            "model": task,
                            "observed_fps": round(fps, 3),
                            "drop_count_sec": None,
                            "drop_count_total": None,
                            "queue_depth": None,
                            "image_width": int(w),
                            "image_height": int(h),
                            "latency_ms": round(res["inference_ms"], 3),
                        }
                    )
                else:
                    futures = {
                        task: pool.submit(run_single_model, model, task, frame)
                        for task, model in models.items()
                    }
                    for task, fut in futures.items():
                        res = fut.result()
                        task_results[task] = res
                        model_fps[(camera_id, task)].append(time.time())
                        fps = 0.0
                        dq = model_fps[(camera_id, task)]
                        if len(dq) >= 2:
                            fps = (len(dq) - 1) / max(1e-6, dq[-1] - dq[0])
                        metrics_queue.put(
                            {
                                "timestamp": now_iso(),
                                "event": "model_fps",
                                "camera_id": camera_id,
                                "model": task,
                                "observed_fps": round(fps, 3),
                                "drop_count_sec": None,
                                "drop_count_total": None,
                                "queue_depth": None,
                                "image_width": int(w),
                                "image_height": int(h),
                                "latency_ms": round(res["inference_ms"], 3),
                            }
                        )

                detect_payload = task_results.get("detect", {}).get("payload", {})
                classify_payload = task_results.get("classify", {}).get("payload", {})
                pose_payload = task_results.get("pose", {}).get("payload", {})
                detections = detect_payload.get("detections", [])
                people = pose_payload.get("people", [])
                phone_detected = any(d.get("label") == "cell phone" for d in detections)

                fused = {
                    "timestamp": now_iso(),
                    "camera_id": camera_id,
                    "frame_id": frame_id,
                    "ts_capture": ts_capture,
                    "image_width": int(w),
                    "image_height": int(h),
                    "detect": detect_payload,
                    "classify": classify_payload,
                    "pose": pose_payload,
                    "derived": {
                        "num_people": len(people),
                        "phone_detected": phone_detected,
                        "top_class": classify_payload.get("top1_label"),
                    },
                    "timing_ms": {k: round(v["inference_ms"], 3) for k, v in task_results.items()},
                }
                fused_file.write(json.dumps(fused) + "\n")

                ann = annotate_frame(frame, fused)
                writer_packet = {
                    "camera_id": camera_id,
                    "frame_id": frame_id,
                    "frame": ann,
                    "ts_capture": ts_capture,
                }
                inserted, _ = put_with_drop_oldest(writer_queue, writer_packet)
                if not inserted:
                    writer_drop_total[camera_id] += 1
                    metrics_queue.put(
                        {
                            "timestamp": now_iso(),
                            "event": "writer_drop",
                            "camera_id": camera_id,
                            "model": "writer",
                            "observed_fps": None,
                            "drop_count_sec": 1,
                            "drop_count_total": writer_drop_total[camera_id],
                            "queue_depth": safe_queue_size(writer_queue),
                            "image_width": int(w),
                            "image_height": int(h),
                            "latency_ms": None,
                        }
                    )

                fused_fps[camera_id].append(time.time())
                dqf = fused_fps[camera_id]
                fused_rate = 0.0
                if len(dqf) >= 2:
                    fused_rate = (len(dqf) - 1) / max(1e-6, dqf[-1] - dqf[0])
                metrics_queue.put(
                    {
                        "timestamp": now_iso(),
                        "event": "fused_fps",
                        "camera_id": camera_id,
                        "model": "fused",
                        "observed_fps": round(fused_rate, 3),
                        "drop_count_sec": None,
                        "drop_count_total": None,
                        "queue_depth": None,
                        "image_width": int(w),
                        "image_height": int(h),
                        "latency_ms": round((time.time() - ts_capture) * 1000.0, 3),
                    }
                )
                continue

            assert result_queue is not None
            if inflight_by_cam[camera_id] >= max_inflight_per_cam:
                inflight_drop_total[camera_id] += 1
                metrics_queue.put(
                    {
                        "timestamp": now_iso(),
                        "event": "inflight_drop",
                        "camera_id": camera_id,
                        "model": "fused",
                        "observed_fps": None,
                        "drop_count_sec": 1,
                        "drop_count_total": inflight_drop_total[camera_id],
                        "queue_depth": sum((safe_queue_size(x) or 0) for x in frame_queues),
                        "image_width": int(w),
                        "image_height": int(h),
                        "latency_ms": round(age_ms, 3),
                    }
                )
                continue

            key = (camera_id, int(frame_id))
            pending_results[key] = {
                "frame": frame,
                "camera_id": camera_id,
                "frame_id": int(frame_id),
                "ts_capture": ts_capture,
                "image_width": int(w),
                "image_height": int(h),
                "results": {},
            }
            inflight_by_cam[camera_id] += 1
            for task in model_tasks:
                job = {
                    "frame": frame,
                    "camera_id": camera_id,
                    "frame_id": int(frame_id),
                    "ts_capture": ts_capture,
                    "image_width": int(w),
                    "image_height": int(h),
                }
                put_with_drop_oldest(task_queues[task], job)
            drain_parallel_results()

        if model_parallel and worker_stop is not None:
            worker_stop.set()
            for task in model_tasks:
                try:
                    task_queues[task].put(None, timeout=0.1)
                except Exception:
                    pass
            for th in workers:
                th.join(timeout=1.0)

    try:
        writer_queue.put(None, timeout=1.0)
    except Exception:
        pass


def writer_process(
    writer_queue: Any,
    metrics_queue: Any,
    stop_event: Any,
    output_dir: str,
    camera_ids: List[str],
    target_fps: float,
) -> None:
    out_dir = Path(output_dir)
    videos_dir = out_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    camera_writers: Dict[str, cv2.VideoWriter] = {}
    camera_sizes: Dict[str, Tuple[int, int]] = {}  # (w, h)
    latest_frames: Dict[str, np.ndarray] = {}
    grid_writer: Optional[cv2.VideoWriter] = None
    grid_size: Optional[Tuple[int, int]] = None
    base_size: Optional[Tuple[int, int]] = None
    writer_fps_windows: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=30))
    writer_target_fps = target_fps if target_fps > 0 else 15.0
    tick_period = 1.0 / max(1e-6, writer_target_fps)

    cams_sorted = sorted(camera_ids)
    cols = int(math.ceil(math.sqrt(max(1, len(cams_sorted)))))
    rows = int(math.ceil(len(cams_sorted) / cols))

    def ensure_camera_writer(cam_id: str, w: int, h: int) -> None:
        if cam_id in camera_writers:
            return
        out_file = videos_dir / f"camera_{cam_id}_fused.mp4"
        camera_writers[cam_id] = cv2.VideoWriter(str(out_file), fourcc, writer_target_fps, (w, h))
        camera_sizes[cam_id] = (w, h)

    def ensure_grid_writer(tile_w: int, tile_h: int) -> None:
        nonlocal grid_writer, grid_size
        if grid_writer is not None:
            return
        gw = tile_w * cols
        gh = tile_h * rows
        grid_size = (gw, gh)
        out_file = videos_dir / "grid_all_cameras.mp4"
        grid_writer = cv2.VideoWriter(str(out_file), fourcc, writer_target_fps, grid_size)

    def waiting_frame(cam_id: str, w: int, h: int) -> np.ndarray:
        tile = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.putText(
            tile,
            f"waiting: {cam_id}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (200, 200, 200),
            2,
            cv2.LINE_AA,
        )
        return tile

    def ensure_all_writers(tile_w: int, tile_h: int) -> None:
        for cid in cams_sorted:
            if cid in camera_writers:
                continue
            ensure_camera_writer(cid, tile_w, tile_h)
        ensure_grid_writer(tile_w, tile_h)

    producer_done = False
    next_tick = time.time()
    while True:
        # Drain all available packets to keep latest frame per camera.
        while True:
            try:
                packet = writer_queue.get_nowait()
            except queue.Empty:
                break
            if packet is None:
                producer_done = True
                continue
            cam_id = packet["camera_id"]
            frame = packet["frame"]
            latest_frames[cam_id] = frame
            if base_size is None:
                h, w = frame.shape[:2]
                base_size = (int(w), int(h))
                ensure_all_writers(base_size[0], base_size[1])

        if base_size is None:
            if producer_done:
                break
            time.sleep(0.01)
            continue

        now = time.time()
        if now < next_tick:
            time.sleep(min(0.01, next_tick - now))
            continue
        if now - next_tick > tick_period * 4:
            next_tick = now

        tile_w, tile_h = base_size
        rendered: Dict[str, np.ndarray] = {}
        for cid in cams_sorted:
            cw, ch = camera_sizes[cid]
            frame = latest_frames.get(cid)
            if frame is None:
                out_frame = waiting_frame(cid, cw, ch)
            else:
                out_frame = frame if (frame.shape[1] == cw and frame.shape[0] == ch) else cv2.resize(frame, (cw, ch))
            camera_writers[cid].write(out_frame)
            rendered[cid] = out_frame

            metrics_queue.put(
                {
                    "timestamp": now_iso(),
                    "event": "writer_frame",
                    "camera_id": cid,
                    "model": "writer",
                    "observed_fps": None,
                    "drop_count_sec": None,
                    "drop_count_total": None,
                    "queue_depth": safe_queue_size(writer_queue),
                    "image_width": int(cw),
                    "image_height": int(ch),
                    "latency_ms": None,
                }
            )
            writer_fps_windows[cid].append(time.time())
            dq = writer_fps_windows[cid]
            observed = 0.0
            if len(dq) >= 2:
                observed = (len(dq) - 1) / max(1e-6, dq[-1] - dq[0])
            metrics_queue.put(
                {
                    "timestamp": now_iso(),
                    "event": "writer_fps",
                    "camera_id": cid,
                    "model": "writer",
                    "observed_fps": round(observed, 3),
                    "drop_count_sec": None,
                    "drop_count_total": None,
                    "queue_depth": safe_queue_size(writer_queue),
                    "image_width": int(cw),
                    "image_height": int(ch),
                    "latency_ms": None,
                }
            )

        if grid_writer is not None and grid_size is not None:
            canvas = np.zeros((tile_h * rows, tile_w * cols, 3), dtype=np.uint8)
            for idx, cid in enumerate(cams_sorted):
                rr = idx // cols
                cc = idx % cols
                y1, y2 = rr * tile_h, (rr + 1) * tile_h
                x1, x2 = cc * tile_w, (cc + 1) * tile_w
                canvas[y1:y2, x1:x2] = rendered[cid]
            grid_writer.write(canvas)

        next_tick += tick_period
        if producer_done:
            break

    for w in camera_writers.values():
        w.release()
    if grid_writer is not None:
        grid_writer.release()


def metrics_process(
    metrics_queue: Any,
    stop_event: Any,
    output_dir: str,
    interval: float,
    gpu_index: str,
    source_pid: int,
    inference_pid: int,
    writer_pid: int,
) -> None:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sys_csv = out_dir / "samples_system.csv"
    pipeline_csv = out_dir / "samples_pipeline.csv"

    source_ps = psutil.Process(source_pid)
    inference_ps = psutil.Process(inference_pid)
    writer_ps = psutil.Process(writer_pid)
    for p in [source_ps, inference_ps, writer_ps]:
        try:
            p.cpu_percent(interval=None)
        except Exception:
            pass

    system_rows: List[Dict[str, Any]] = []
    pipeline_rows: List[Dict[str, Any]] = []
    last_t = 0.0

    while True:
        now = time.time()
        if now - last_t >= interval:
            vm = psutil.virtual_memory()
            g = read_gpu(gpu_index)
            b = read_battery()
            row = {
                "timestamp": now_iso(),
                "cpu_percent_system": psutil.cpu_percent(interval=None),
                "ram_percent_system": vm.percent,
                "ram_used_gb_system": vm.used / (1024**3),
                "gpu_util_percent": g["gpu_util_percent"],
                "gpu_mem_util_percent": g["gpu_mem_util_percent"],
                "gpu_power_w": g["gpu_power_w"],
                "gpu_mem_used_mb": g["gpu_mem_used_mb"],
                "battery_percent": b["battery_percent"],
                "battery_plugged": b["battery_plugged"],
                "cpu_percent_source_proc": None,
                "cpu_percent_inference_proc": None,
                "cpu_percent_writer_proc": None,
                "rss_mb_source_proc": None,
                "rss_mb_inference_proc": None,
                "rss_mb_writer_proc": None,
            }
            for name, proc in [("source", source_ps), ("inference", inference_ps), ("writer", writer_ps)]:
                try:
                    row[f"cpu_percent_{name}_proc"] = proc.cpu_percent(interval=None)
                    row[f"rss_mb_{name}_proc"] = proc.memory_info().rss / (1024 * 1024)
                except Exception:
                    pass
            system_rows.append(row)
            last_t = now

        drained = False
        while True:
            try:
                ev = metrics_queue.get_nowait()
                pipeline_rows.append(ev)
                drained = True
            except queue.Empty:
                break

        if stop_event.is_set() and not drained:
            # Give producers a moment to flush.
            time.sleep(0.2)
            try:
                ev = metrics_queue.get_nowait()
                pipeline_rows.append(ev)
                continue
            except queue.Empty:
                break

        time.sleep(0.01)

    if system_rows:
        with sys_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(system_rows[0].keys()))
            w.writeheader()
            w.writerows(system_rows)
    if pipeline_rows:
        with pipeline_csv.open("w", newline="") as f:
            fieldnames: List[str] = []
            seen = set()
            for row in pipeline_rows:
                for k in row.keys():
                    if k not in seen:
                        seen.add(k)
                        fieldnames.append(k)
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(pipeline_rows)


def summarize_run(out_dir: Path) -> None:
    summary_path = out_dir / "summary.json"
    txt_path = out_dir / "summary.txt"
    pipeline_path = out_dir / "samples_pipeline.csv"
    system_path = out_dir / "samples_system.csv"

    payload: Dict[str, Any] = {"created_at": now_iso(), "files": {}}
    if system_path.exists():
        srows = []
        with system_path.open() as f:
            reader = csv.DictReader(f)
            srows = list(reader)
        payload["files"]["samples_system_csv"] = str(system_path)
        payload["system_rows"] = len(srows)
    if pipeline_path.exists():
        prows = []
        with pipeline_path.open() as f:
            reader = csv.DictReader(f)
            prows = list(reader)
        payload["files"]["samples_pipeline_csv"] = str(pipeline_path)
        payload["pipeline_rows"] = len(prows)

        by_model: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in prows:
            by_model[r.get("model", "unknown")].append(r)

        model_summary: Dict[str, Any] = {}
        for model, rows in by_model.items():
            fps_vals = []
            lat_vals = []
            for r in rows:
                v = r.get("observed_fps")
                if v not in (None, "", "None"):
                    try:
                        fps_vals.append(float(v))
                    except ValueError:
                        pass
                lat = r.get("latency_ms")
                if lat not in (None, "", "None"):
                    try:
                        lat_vals.append(float(lat))
                    except ValueError:
                        pass
            lat_p95 = None
            if lat_vals:
                l_sorted = sorted(lat_vals)
                lat_p95 = l_sorted[int(0.95 * (len(l_sorted) - 1))]
            model_summary[model] = {
                "rows": len(rows),
                "observed_fps_avg": (sum(fps_vals) / len(fps_vals)) if fps_vals else None,
                "observed_fps_max": max(fps_vals) if fps_vals else None,
                "latency_ms_avg": (sum(lat_vals) / len(lat_vals)) if lat_vals else None,
                "latency_ms_p95": lat_p95,
                "latency_ms_max": max(lat_vals) if lat_vals else None,
            }
        payload["pipeline_by_model"] = model_summary

    summary_path.write_text(json.dumps(payload, indent=2))
    lines = [
        f"Benchmark output: {out_dir}",
        f"Summary JSON: {summary_path}",
    ]
    if "pipeline_by_model" in payload:
        lines.append("")
        lines.append("[Observed FPS by model]")
        for model, d in payload["pipeline_by_model"].items():
            lines.append(
                f"{model}: rows={d['rows']} avg_fps={d['observed_fps_avg']} max_fps={d['observed_fps_max']}"
                f" lat_ms_avg={d['latency_ms_avg']} lat_ms_p95={d['latency_ms_p95']} lat_ms_max={d['latency_ms_max']}"
            )
    txt_path.write_text("\n".join(lines) + "\n")


def discover_sources(source_dir: Path) -> List[str]:
    videos = sorted([str(p) for p in source_dir.glob("*.mp4")])
    videos += sorted([str(p) for p in source_dir.glob("*.MP4")])
    return sorted(set(videos))


def parse_tasks(raw: str) -> List[str]:
    valid = {"detect", "classify", "pose"}
    tasks = [x.strip().lower() for x in raw.split(",") if x.strip()]
    if not tasks:
        raise ValueError("no tasks provided")
    bad = [t for t in tasks if t not in valid]
    if bad:
        raise ValueError(f"unsupported tasks: {', '.join(sorted(set(bad)))}")
    deduped: List[str] = []
    seen = set()
    for t in tasks:
        if t in seen:
            continue
        seen.add(t)
        deduped.append(t)
    return deduped


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Streaming benchmark: camera simulation + fused detect/classify/pose + metrics."
    )
    parser.add_argument("--sources", default="videos", help="Directory with source mp4 files.")
    parser.add_argument("--duration-sec", type=int, default=300, help="Benchmark runtime in seconds.")
    parser.add_argument(
        "--target-fps",
        type=float,
        default=15.0,
        help="Target ingest FPS per camera. Use <=0 to follow native source FPS.",
    )
    parser.add_argument("--queue-size", type=int, default=64, help="Inter-process queue size.")
    parser.add_argument("--sample-interval", type=float, default=0.5, help="System telemetry sample interval.")
    parser.add_argument("--gpu-index", default="0", help="GPU index for nvidia-smi sampling.")
    parser.add_argument("--output-dir", default="benchmarks", help="Output root directory.")
    parser.add_argument(
        "--max-latency-ms",
        type=float,
        default=1200.0,
        help="Drop frames older than this at inference dequeue for bounded real-time latency.",
    )
    parser.add_argument(
        "--model-sync",
        action="store_true",
        help="Run detect/classify/pose in synchronized per-frame mode (disables default async model-parallel mode).",
    )
    parser.add_argument("--detect-model", default="yolo11n.pt", help="Detection model path/name.")
    parser.add_argument("--classify-model", default="yolo11n-cls.pt", help="Classification model path/name.")
    parser.add_argument("--pose-model", default="yolo11n-pose.pt", help="Pose model path/name.")
    parser.add_argument(
        "--tasks",
        default="detect,classify,pose",
        help="Comma-separated model tasks to run. Options: detect,classify,pose",
    )
    parser.add_argument("--no-progress", action="store_true", help="Disable rich progress rendering.")
    args = parser.parse_args()
    try:
        selected_tasks = parse_tasks(args.tasks)
    except ValueError as e:
        print(f"Error: {e}")
        return 1

    os.environ.setdefault("XDG_CONFIG_HOME", str((Path.cwd() / ".config").resolve()))
    os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".config" / "matplotlib").resolve()))
    Path(os.environ["XDG_CONFIG_HOME"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    source_dir = Path(args.sources)
    if not source_dir.exists():
        print(f"Error: source directory not found: {source_dir}")
        return 1

    source_files = discover_sources(source_dir)
    if not source_files:
        print(f"Error: no mp4 files found in {source_dir}")
        return 1

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir) / ts
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "created_at": now_iso(),
        "settings": vars(args),
        "source_files": source_files,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    import multiprocessing as mp

    mp.set_start_method("spawn", force=True)
    frame_queues: List[Any] = [mp.Queue(maxsize=args.queue_size) for _ in source_files]
    writer_queue: Any = mp.Queue(maxsize=args.queue_size)
    metrics_queue: Any = mp.Queue(maxsize=10000)
    stop_event = mp.Event()

    camera_ids = [Path(s).stem for s in source_files]

    source_p = mp.Process(
        target=source_process,
        args=(source_files, frame_queues, metrics_queue, stop_event, args.target_fps),
        name="source_process",
    )
    infer_p = mp.Process(
        target=inference_process,
        args=(
            frame_queues,
            camera_ids,
            writer_queue,
            metrics_queue,
            stop_event,
            str(out_dir),
            args.max_latency_ms,
            (not args.model_sync),
            args.detect_model,
            args.classify_model,
            args.pose_model,
            selected_tasks,
        ),
        name="inference_process",
    )
    writer_p = mp.Process(
        target=writer_process,
        args=(writer_queue, metrics_queue, stop_event, str(out_dir), camera_ids, args.target_fps),
        name="writer_process",
    )

    source_p.start()
    infer_p.start()
    writer_p.start()

    metrics_p = mp.Process(
        target=metrics_process,
        args=(
            metrics_queue,
            stop_event,
            str(out_dir),
            args.sample_interval,
            args.gpu_index,
            source_p.pid,
            infer_p.pid,
            writer_p.pid,
        ),
        name="metrics_process",
    )
    metrics_p.start()

    deadline = time.time() + args.duration_sec
    progress_enabled = RICH_AVAILABLE and (not args.no_progress)
    console = Console() if progress_enabled else None
    try:
        if progress_enabled and console is not None:
            cols = [
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("{task.percentage:>3.0f}%"),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                TextColumn("q_in={task.fields[q_in]} q_out={task.fields[q_out]}"),
                TextColumn("src={task.fields[src]} inf={task.fields[inf]} wr={task.fields[wr]}"),
            ]
            with Progress(*cols, console=console, transient=False) as progress:
                tid = progress.add_task(
                    "Streaming benchmark",
                    total=float(args.duration_sec),
                    q_in="-",
                    q_out="-",
                    src="up",
                    inf="up",
                    wr="up",
                )
                while time.time() < deadline:
                    src_alive = source_p.is_alive()
                    inf_alive = infer_p.is_alive()
                    wr_alive = writer_p.is_alive()
                    q_in_total = sum((safe_queue_size(q) or 0) for q in frame_queues)
                    q_in_max = max([safe_queue_size(q) or 0 for q in frame_queues]) if frame_queues else 0
                    progress.update(
                        tid,
                        completed=min(args.duration_sec, time.time() - (deadline - args.duration_sec)),
                        q_in=f"{q_in_total}/{q_in_max}",
                        q_out=safe_queue_size(writer_queue) if safe_queue_size(writer_queue) is not None else "-",
                        src="up" if src_alive else "down",
                        inf="up" if inf_alive else "down",
                        wr="up" if wr_alive else "down",
                    )
                    if not src_alive or not inf_alive or not wr_alive:
                        progress.update(tid, description="Stopped early: child process exited")
                        break
                    time.sleep(0.2)
        else:
            last_log = 0.0
            while time.time() < deadline:
                if not source_p.is_alive() or not infer_p.is_alive() or not writer_p.is_alive():
                    print("Stopped early: child process exited.")
                    break
                now = time.time()
                if now - last_log >= 5.0:
                    elapsed = int(now - (deadline - args.duration_sec))
                    remain = max(0, int(deadline - now))
                    q_in_total = sum((safe_queue_size(q) or 0) for q in frame_queues)
                    q_in_max = max([safe_queue_size(q) or 0 for q in frame_queues]) if frame_queues else 0
                    print(
                        f"[progress] elapsed={elapsed}s remaining={remain}s "
                        f"q_in={q_in_total}/{q_in_max} q_out={safe_queue_size(writer_queue)}"
                    )
                    last_log = now
                time.sleep(0.2)
    finally:
        stop_event.set()
        for p in [source_p, infer_p, writer_p]:
            p.join(timeout=10.0)
        for p in [source_p, infer_p, writer_p]:
            if p.is_alive():
                p.terminate()
        metrics_p.join(timeout=10.0)
        if metrics_p.is_alive():
            metrics_p.terminate()

    summarize_run(out_dir)
    if console is not None:
        console.print(f"[bold green]Done.[/bold green] Outputs: [cyan]{out_dir}[/cyan]")
    else:
        print(f"Done. Outputs: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
