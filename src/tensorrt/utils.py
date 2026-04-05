# utils.py
# Purpose: Utility functions to load TensorRT engine and manage I/O buffers.

import tensorrt as trt
import numpy as np
import os

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


def load_engine(engine_path):
    if not os.path.exists(engine_path):
        raise FileNotFoundError(f"[ERROR] Engine file not found: {engine_path}")

    print(f"[INFO] Loading TensorRT engine from: {engine_path}")
    runtime = trt.Runtime(TRT_LOGGER)
    with open(engine_path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    print("[INFO] Engine loaded successfully.")
    return engine


def allocate_buffers(engine):
    import pycuda.driver as cuda
    inputs, outputs, bindings = [], [], []
    stream = cuda.Stream()

    for binding in engine:
        shape = engine.get_binding_shape(binding)
        size = trt.volume(shape)
        dtype = trt.nptype(engine.get_binding_dtype(binding))
        host_mem = cuda.pagelocked_empty(size, dtype)
        device_mem = cuda.mem_alloc(host_mem.nbytes)
        bindings.append(int(device_mem))

        if engine.binding_is_input(binding):
            inputs.append({"host": host_mem, "device": device_mem})
        else:
            outputs.append({"host": host_mem, "device": device_mem})

    return inputs, outputs, bindings, stream


def run_inference(context, inputs, outputs, bindings, stream):
    import pycuda.driver as cuda
    for inp in inputs:
        cuda.memcpy_htod_async(inp["device"], inp["host"], stream)
    context.execute_async_v2(bindings=bindings, stream_handle=stream.handle)
    for out in outputs:
        cuda.memcpy_dtoh_async(out["host"], out["device"], stream)
    stream.synchronize()
    return [out["host"] for out in outputs]
