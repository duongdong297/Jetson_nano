#!/bin/bash
# export.sh
# Purpose: Runs the ONNX export pipeline.

set -e
echo "[INFO] Starting ONNX export"
python -m src.export.export_onnx
echo "[INFO] Verifying ONNX model"
python -m src.export.verify_onnx
echo "[INFO] Export pipeline complete."
