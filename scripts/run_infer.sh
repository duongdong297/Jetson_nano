#!/bin/bash
# run_infer.sh
# Purpose: Runs TensorRT inference on a given image.

set -e
IMAGE_PATH=${1:-"data/sample.jpg"}
echo "[INFO] Running inference on: $IMAGE_PATH"
python src/inference/infer_trt.py "$IMAGE_PATH"
