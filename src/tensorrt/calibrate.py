# calibrate.py
# Purpose: INT8 calibration for TensorRT engine on Jetson Nano.

import tensorrt as trt
import numpy as np
import os
from PIL import Image

CACHE_FILE   = "models/engine/calibration.cache"
CALIB_DIR    = "data/calibration"
INPUT_SHAPE  = (1, 3, 224, 224)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _preprocess(image_path, input_shape):
    _, _, h, w = input_shape
    img = Image.open(image_path).convert("RGB").resize((w, h), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    arr = arr.transpose(2, 0, 1)
    return np.ascontiguousarray(arr[np.newaxis], dtype=np.float32)


class Int8Calibrator(trt.IInt8MinMaxCalibrator):
    def __init__(
        self,
        data_dir=CALIB_DIR,
        cache_file=CACHE_FILE,
        input_shape=INPUT_SHAPE,
        batch_size=1,
    ):
        super().__init__()
        self.cache_file  = cache_file
        self.input_shape = input_shape
        self.batch_size  = batch_size

        exts = (".jpg", ".jpeg", ".png", ".bmp")
        self.image_files = [
            os.path.join(data_dir, f)
            for f in sorted(os.listdir(data_dir))
            if f.lower().endswith(exts)
        ]
        if not self.image_files:
            raise RuntimeError(f"[ERROR] No images found in calibration dir: {data_dir}")

        print(f"[INFO] Calibration: {len(self.image_files)} images found in {data_dir}")
        self.index       = 0
        self._device_input = None

    # --- trt.IInt8MinMaxCalibrator interface ---

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        if self.index + self.batch_size > len(self.image_files):
            return None

        import pycuda.driver as cuda

        batch = np.zeros(self.input_shape, dtype=np.float32)
        for i in range(self.batch_size):
            batch[i] = _preprocess(self.image_files[self.index + i], self.input_shape)

        self.index += self.batch_size

        if self._device_input is None:
            self._device_input = cuda.mem_alloc(batch.nbytes)

        cuda.memcpy_htod(self._device_input, batch)
        print(f"[INFO] Calibrating batch ending at index {self.index}/{len(self.image_files)}")
        return [int(self._device_input)]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            print(f"[INFO] Reading calibration cache: {self.cache_file}")
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
        with open(self.cache_file, "wb") as f:
            f.write(cache)
        print(f"[INFO] Calibration cache saved: {self.cache_file}")


if __name__ == "__main__":
    # Quick smoke-test: instantiate calibrator (needs data/calibration/ images)
    calibrator = Int8Calibrator()
    print(f"[INFO] Calibrator ready. Batch size: {calibrator.get_batch_size()}")
