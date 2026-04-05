# preprocess.py
# Purpose: Image preprocessing — resize and normalize for model input.

from pathlib import Path

import numpy as np
from PIL import Image

INPUT_SIZE = (224, 224)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(image_path):
    img = Image.open(Path(image_path)).convert("RGB")
    img = img.resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    img_np = np.array(img, dtype=np.float32) / 255.0
    img_np = (img_np - MEAN) / STD
    img_np = img_np.transpose(2, 0, 1)          # HWC -> CHW
    img_np = np.expand_dims(img_np, axis=0)     # -> (1, 3, 224, 224)
    return np.ascontiguousarray(img_np, dtype=np.float32)


if __name__ == "__main__":
    import sys
    tensor = preprocess_image(sys.argv[1])
    print(f"[INFO] Preprocessed tensor shape: {tensor.shape}, dtype: {tensor.dtype}")
