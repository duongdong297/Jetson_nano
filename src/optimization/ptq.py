import os
import sys
import copy
import yaml
import torch
import torch.nn as nn
from modelling.arcface import MobileFacenet

# I/O helpers

def load_model(path: str) -> nn.Module:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    model = MobileFacenet()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    model.eval()
    print(f"[load_model] Loaded model from '{path}'")
    return model


def save_model(model: nn.Module, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(model, path)
    print(f"[ptq] Saved quantized model to '{path}'")


# Quantization strategies

def quantize_fp16(model: nn.Module) -> nn.Module:
    fp16_model = copy.deepcopy(model)
    fp16_model = fp16_model.half()
    fp16_model.eval()
    print("[ptq] Converted model to FP16 (half precision)")
    return fp16_model


def quantize_dynamic_int8(
    model: nn.Module,
    layers: set | None = None,
) -> nn.Module:
    if layers is None:
        layers = {nn.Linear}

    int8_model = torch.quantization.quantize_dynamic(
        model,
        qconfig_spec=layers,
        dtype=torch.qint8,
    )
    print(f"[ptq] Applied dynamic INT8 quantization to layers: "
          f"{[c.__name__ for c in layers]}")
    return int8_model


# Model size utility

def model_size_mb(model: nn.Module) -> float:
    
    total_bytes = 0
    for p in model.parameters():
        total_bytes += p.nelement() * p.element_size()
    for b in model.buffers():
        total_bytes += b.nelement() * b.element_size()
    return total_bytes / (1024 ** 2)


# Pipeline entry point

def run_ptq(config_path: str = "configs/quantization.yaml") -> nn.Module:
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)

    assert cfg.get("mode", "ptq") == "ptq", \
        "quantization.yaml 'mode' must be 'ptq' to run ptq.py"

    model_path  = cfg["model_path"]
    output_path = cfg["output_path"]
    ptq_mode    = cfg.get("ptq_mode", "fp16")   # "fp16" | "int8" | "both"

    print("=" * 60)
    print("  Edge AI — Post-Training Quantization (PTQ)")
    print("=" * 60)
    print(f"  Mode        : {ptq_mode}")
    print(f"  Source      : {model_path}")
    print(f"  Output      : {output_path}")
    print("=" * 60)

    model = load_model(model_path)
    size_before = model_size_mb(model)
    print(f"\n  Model size (FP32): {size_before:.2f} MB")

    if ptq_mode == "fp16":
        quantized = quantize_fp16(model)
    elif ptq_mode == "int8":
        quantized = quantize_dynamic_int8(model)
    elif ptq_mode == "both":
        quantized = quantize_fp16(model)
        quantized = quantize_dynamic_int8(quantized)
    else:
        raise ValueError(f"Unknown ptq_mode '{ptq_mode}'. "
                         "Choose 'fp16', 'int8', or 'both'.")

    size_after = model_size_mb(quantized)
    reduction  = (1 - size_after / size_before) * 100
    print(f"\n  Model size (after): {size_after:.2f} MB "
          f"(reduced by {reduction:.1f}%)")

    save_model(quantized, output_path)
    print("\n[ptq] Pipeline complete.")
    print("=" * 60)
    return quantized


if __name__ == "__main__":
    cfg = sys.argv[1] if len(sys.argv) > 1 else "configs/quantization.yaml"
    run_ptq(config_path=cfg)