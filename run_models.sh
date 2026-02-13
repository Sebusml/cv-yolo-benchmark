#!/usr/bin/env bash
set -euo pipefail

SOURCE_DIR="${1:-videos}"
RUNS_ROOT="${2:-runs}"

YOLO_BIN=".venv/bin/yolo"
XDG_CONFIG_HOME="$(pwd)/.config"

if [[ ! -x "$YOLO_BIN" ]]; then
  echo "Error: $YOLO_BIN not found or not executable."
  echo "Create your virtual environment and install dependencies first."
  exit 1
fi

if [[ ! -d "$SOURCE_DIR" ]]; then
  echo "Error: source directory '$SOURCE_DIR' does not exist."
  exit 1
fi

mkdir -p "$XDG_CONFIG_HOME"

echo "Running detection (yolo11n.pt) on $SOURCE_DIR ..."
XDG_CONFIG_HOME="$XDG_CONFIG_HOME" "$YOLO_BIN" detect predict \
  model=yolo11n.pt \
  source="$SOURCE_DIR" \
  project="$RUNS_ROOT" \
  name=detect_yolo11n \
  exist_ok=True

echo "Running classification (yolo11n-cls.pt) on $SOURCE_DIR ..."
XDG_CONFIG_HOME="$XDG_CONFIG_HOME" "$YOLO_BIN" classify predict \
  model=yolo11n-cls.pt \
  source="$SOURCE_DIR" \
  project="$RUNS_ROOT" \
  name=classify_yolo11n \
  exist_ok=True

echo "Running pose (yolo11n-pose.pt) on $SOURCE_DIR ..."
XDG_CONFIG_HOME="$XDG_CONFIG_HOME" "$YOLO_BIN" pose predict \
  model=yolo11n-pose.pt \
  source="$SOURCE_DIR" \
  project="$RUNS_ROOT" \
  name=pose_yolo11n \
  exist_ok=True

echo "Done. Outputs are under '$RUNS_ROOT/'."
