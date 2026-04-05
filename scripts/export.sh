#!/bin/bash
# export.sh
# Purpose: Runs the ONNX export pipeline.

set -e
echo "[INFO] Starting ONNX export..."
python src/export/export_onnx.py
echo "[INFO] Verifying ONNX model..."
python src/export/verify_onnx.py
echo "[INFO] Export pipeline complete."
