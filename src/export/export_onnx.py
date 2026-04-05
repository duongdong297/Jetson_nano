# export_onnx.py
# Purpose: Exports trained face recognition models to ONNX format for deployment.

import os
import torch

def load_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"[ERROR] Model file not found: {model_path}")

    print(f"[INFO] Loading model from: {model_path}")
    model = torch.load(model_path, map_location="cpu", weights_only=False)
    model.eval()
    print("[INFO] Model loaded successfully and set to eval mode on CPU.")
    return model


def export_to_onnx(model, output_path, input_shape):
    model = model.to("cpu")
    dummy_input = torch.randn(input_shape)

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        opset_version=11,
        input_names=["input"],
        output_names=["output"],
    )
    print(f"[INFO] Model successfully exported to ONNX: {output_path}")


INPUT_SHAPE = (1, 3, 224, 224)
MODEL_PATH = "models/original/model.pt"
ONNX_PATH = "models/onnx/model.onnx"


def main():
    print("[INFO] Starting ONNX export pipeline...")

    print(f"[INFO] Loading model from: {MODEL_PATH}")
    model = load_model(MODEL_PATH)

    print(f"[INFO] Exporting model to ONNX: {ONNX_PATH}")
    export_to_onnx(model, ONNX_PATH, INPUT_SHAPE)

    print("[INFO] Done. ONNX export completed successfully.")


if __name__ == "__main__":
    main()
