# infer_trt.py
# Purpose: Runs face recognition inference using a TensorRT engine.

import numpy as np
import pycuda.autoinit  # noqa: F401
from src.tensorrt.utils import load_engine, allocate_buffers, run_inference
from src.inference.preprocess import preprocess_image
from src.common.config import load_config
from src.common.logger import get_logger

logger = get_logger(__name__)
config = load_config()

ENGINE_PATH = config.get("engine_path", "models/engine/model.engine")


def infer(image_path):
    logger.info(f"Running inference on: {image_path}")

    input_tensor = preprocess_image(image_path)

    engine = load_engine(ENGINE_PATH)
    context = engine.create_execution_context()
    inputs, outputs, bindings, stream = allocate_buffers(engine)

    np.copyto(inputs[0]["host"], input_tensor.ravel())
    results = run_inference(context, inputs, outputs, bindings, stream)

    logger.info("Inference complete.")
    return results[0]


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python infer_trt.py <image_path>")
        sys.exit(1)
    output = infer(sys.argv[1])
    print(f"[RESULT] Output vector shape: {output.shape}")
