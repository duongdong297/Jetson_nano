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


def export_to_onnx(model, output_path, input_shape, use_fp16=False):
    model = model.to("cpu")
    
    # Convert model to FP16 if quantized
    if use_fp16:
        model = model.half()
        dummy_input = torch.randn(input_shape, dtype=torch.float16)
        print("[INFO] Model converted to FP16 for export.")
    else:
        dummy_input = torch.randn(input_shape)

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        do_constant_folding=True,
    )
    print(f"[INFO] Model successfully exported to ONNX: {output_path}")


INPUT_SHAPE = (1, 3, 224, 224)
MODEL_PATH = "models/quantized/arcface_quantized.pth"
ONNX_PATH = "models/onnx/arcface.onnx"


def main():
    print("[INFO] Starting ONNX export pipeline...")

    print(f"[INFO] Loading model from: {MODEL_PATH}")
    model = load_model(MODEL_PATH)

    print(f"[INFO] Exporting model to ONNX with FP16 quantization: {ONNX_PATH}")
    export_to_onnx(model, ONNX_PATH, INPUT_SHAPE, use_fp16=True)

    print("[INFO] Done. ONNX export completed successfully.")


if __name__ == "__main__":
    main()
