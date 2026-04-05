#!/bin/bash
# build_engine.sh
# Purpose: Builds TensorRT engine from the exported ONNX model.

set -e
echo "[INFO] Building TensorRT engine..."
python src/tensorrt/build_engine.py
echo "[INFO] TensorRT engine build complete."
