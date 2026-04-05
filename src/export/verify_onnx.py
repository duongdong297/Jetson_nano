# verify_onnx.py
# Purpose: Verifies exported ONNX models for correctness and inference compatibility.

import onnx
import onnxruntime as ort
import torch
import numpy as np

ONNX_PATH = "models/onnx/model.onnx"
PYTORCH_PATH = "models/original/model.pt"
INPUT_SHAPE = (1, 3, 224, 224)


def verify_onnx(model_path):
    try:
        model = onnx.load(model_path)
        onnx.checker.check_model(model)
        print("[INFO] ONNX model is valid.")
    except onnx.checker.ValidationError as e:
        print(f"[ERROR] ONNX model validation failed: {e}")
    except FileNotFoundError:
        print(f"[ERROR] ONNX model file not found: {model_path}")
    except Exception as e:
        print(f"[ERROR] Unexpected error during verification: {e}")


def compare_outputs(pytorch_path, onnx_path, input_shape):
    print("[INFO] Loading PyTorch model...")
    pytorch_model = torch.load(pytorch_path, map_location="cpu", weights_only=False)
    pytorch_model.eval()

    dummy_input = torch.randn(input_shape)

    print("[INFO] Running PyTorch inference...")
    with torch.no_grad():
        pytorch_output = pytorch_model(dummy_input).numpy()

    print("[INFO] Running ONNX Runtime inference...")
    session = ort.InferenceSession(onnx_path)
    input_name = session.get_inputs()[0].name
    onnx_output = session.run(None, {input_name: dummy_input.numpy()})[0]

    if np.allclose(pytorch_output, onnx_output, rtol=1e-03, atol=1e-05):
        print("[INFO] Outputs match — PyTorch and ONNX Runtime produce equivalent results.")
    else:
        print("[WARNING] Outputs differ — results between PyTorch and ONNX Runtime do not match.")


if __name__ == "__main__":
    verify_onnx(ONNX_PATH)
    compare_outputs(PYTORCH_PATH, ONNX_PATH, INPUT_SHAPE)
