# build_engine.py
# Purpose: Compiles ONNX model to TensorRT engine targeting Jetson Nano (ARM + CUDA).

import tensorrt as trt
import os

ONNX_PATH  = "models/onnx/model.onnx"
ENGINE_PATH = "models/engine/model.engine"
TRT_LOGGER  = trt.Logger(trt.Logger.WARNING)

# Jetson Nano: 4GB shared RAM → limit workspace to 256MB
JETSON_WORKSPACE_MB = 256


def build_engine(
    onnx_path,
    engine_path,
    precision="fp16",       # fp32 | fp16 | int8
    dla_core=-1,            # -1 = GPU, 0 or 1 = DLA core (Jetson Nano has 0)
    gpu_fallback=True,
    calibrator=None,        # required when precision="int8"
    workspace_mb=JETSON_WORKSPACE_MB,
):
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"[ERROR] ONNX file not found: {onnx_path}")

    print(f"[INFO] Building TensorRT engine for Jetson Nano")
    print(f"       ONNX     : {onnx_path}")
    print(f"       Precision: {precision.upper()}")
    print(f"       DLA core : {'GPU' if dla_core < 0 else dla_core}")
    print(f"       Workspace: {workspace_mb} MB")

    builder  = trt.Builder(TRT_LOGGER)
    network  = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser   = trt.OnnxParser(network, TRT_LOGGER)
    config   = builder.create_builder_config()

    # Workspace limit — critical for Jetson Nano shared memory
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, workspace_mb * (1 << 20)
    )

    # Precision flags
    if precision == "fp16":
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print("[INFO] FP16 enabled.")
        else:
            print("[WARN] FP16 not supported on this platform, falling back to FP32.")

    elif precision == "int8":
        if builder.platform_has_fast_int8:
            config.set_flag(trt.BuilderFlag.INT8)
            if calibrator is None:
                raise ValueError("[ERROR] INT8 requires a calibrator object.")
            config.int8_calibrator = calibrator
            print("[INFO] INT8 enabled with calibrator.")
        else:
            print("[WARN] INT8 not supported, falling back to FP32.")

    # DLA (Deep Learning Accelerator) — Jetson Nano has 1 DLA core (index 0)
    if dla_core >= 0:
        if builder.num_DLA_cores > 0:
            config.default_device_type = trt.DeviceType.DLA
            config.DLA_core = dla_core
            if gpu_fallback:
                config.set_flag(trt.BuilderFlag.GPU_FALLBACK)
            print(f"[INFO] DLA core {dla_core} enabled (GPU fallback: {gpu_fallback}).")
        else:
            print("[WARN] No DLA cores available, using GPU.")

    # Parse ONNX
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(f"[ERROR] {parser.get_error(i)}")
            raise RuntimeError("[ERROR] Failed to parse ONNX model.")

    print("[INFO] Serializing TensorRT engine (this may take a few minutes on Jetson)...")
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("[ERROR] Engine build failed.")

    os.makedirs(os.path.dirname(engine_path), exist_ok=True)
    with open(engine_path, "wb") as f:
        f.write(serialized_engine)

    print(f"[INFO] Engine saved: {engine_path}")
    print(f"[INFO] Engine size : {os.path.getsize(engine_path) / 1024:.1f} KB")


if __name__ == "__main__":
    import yaml

    with open("configs/deploy.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    jetson = cfg.get("jetson", {})
    build_engine(
        onnx_path    = cfg["paths"]["onnx_model"],
        engine_path  = cfg["paths"]["engine_path"],
        precision    = cfg["model"].get("precision", "fp16"),
        dla_core     = jetson.get("dla_core", -1),
        gpu_fallback = jetson.get("gpu_fallback", True),
        workspace_mb = jetson.get("workspace_mb", JETSON_WORKSPACE_MB),
    )
