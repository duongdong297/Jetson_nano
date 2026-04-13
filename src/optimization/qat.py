
import os
import sys
import copy
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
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
    print(f"[qat] Saved QAT model to '{path}'")


# Dummy data factory (replace with real DataLoader in production)

def make_dummy_loader(
    num_samples: int = 256,
    input_shape: tuple = (3, 112, 112),
    num_classes: int = 512,
    batch_size: int = 32,
) -> DataLoader:
    images = torch.rand(num_samples, *input_shape)
    labels = torch.randint(0, num_classes, (num_samples,))
    dataset = TensorDataset(images, labels)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    print(f"[qat] Dummy loader: {num_samples} samples, "
          f"batch={batch_size}, shape={input_shape}")
    return loader


# QAT preparation

def prepare_for_qat(
    model: nn.Module,
    backend: str = "fbgemm",
    fuse_patterns: list | None = None,
) -> nn.Module:
    torch.backends.quantized.engine = backend
    model = copy.deepcopy(model)

    # Optional layer fusion — improves INT8 accuracy and speed
    if fuse_patterns:
        try:
            model = torch.quantization.fuse_modules(model, fuse_patterns)
            print(f"[qat] Fused module patterns: {fuse_patterns}")
        except Exception as exc:
            print(f"[qat] Layer fusion skipped ({exc}). "
                  "This is normal for custom architectures — continuing.")

    # Assign qconfig: per-channel weight quant + per-tensor activation quant
    model.qconfig = torch.quantization.get_default_qat_qconfig(backend)
    print(f"[qat] qconfig assigned (backend='{backend}'): {model.qconfig}")

    # Insert fake-quantize observers into the graph
    prepared = torch.quantization.prepare_qat(model, inplace=False)
    prepared.train()
    print("[qat] Model prepared for QAT (fake-quantize nodes inserted).")
    return prepared


# Simulated QAT training loop

def run_qat_loop(
    model: nn.Module,
    loader: DataLoader,
    epochs: int = 3,
    lr: float = 1e-4,
    freeze_observer_epoch: int = 2,
    freeze_bn_epoch: int = 1,
) -> nn.Module:
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                          weight_decay=1e-4)

    print(f"\n[qat] Starting QAT loop — {epochs} epoch(s), lr={lr}")

    for epoch in range(1, epochs + 1):

        # -- scheduling milestones -------------------------------------------
        if epoch > freeze_observer_epoch:
            model.apply(torch.quantization.disable_observer)
            if epoch == freeze_observer_epoch + 1:
                print(f"  [qat] Epoch {epoch}: observers frozen.")

        if epoch > freeze_bn_epoch:
            model.apply(torch.nn.intrinsic.qat.freeze_bn_stats)
            if epoch == freeze_bn_epoch + 1:
                print(f"  [qat] Epoch {epoch}: BatchNorm stats frozen.")
        # --------------------------------------------------------------------

        model.train()
        epoch_loss = 0.0
        batches    = 0

        for images, labels in loader:
            optimizer.zero_grad()
            outputs = model(images)

            # Handle models that return embeddings (no classifier head)
            if outputs.dim() == 2 and outputs.size(1) != labels.max().item() + 1:
                # Treat as a regression proxy — use MSE on one-hot targets
                one_hot = torch.zeros_like(outputs).scatter_(
                    1, labels.unsqueeze(1), 1.0
                )
                loss = nn.functional.mse_loss(outputs, one_hot)
            else:
                loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            batches    += 1

        avg_loss = epoch_loss / max(batches, 1)
        print(f"  [qat] Epoch {epoch}/{epochs} — avg loss: {avg_loss:.6f}")

    print("[qat] QAT loop complete.")
    return model


# Model conversion

def convert_qat_model(prepared_model: nn.Module) -> nn.Module:
    prepared_model.eval()
    int8_model = torch.quantization.convert(prepared_model, inplace=False)
    int8_model.eval()
    print("[qat] Converted to INT8 quantized model.")
    return int8_model


# Size utility

def model_size_mb(model: nn.Module) -> float:
    """Estimate serialized model size in MB."""
    total = 0
    for p in model.parameters():
        total += p.nelement() * p.element_size()
    for b in model.buffers():
        total += b.nelement() * b.element_size()
    return total / (1024 ** 2)


# Pipeline entry point

def run_qat(config_path: str = "configs/quantization.yaml") -> nn.Module:
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)

    assert cfg.get("mode", "qat") == "qat", \
        "quantization.yaml 'mode' must be 'qat' to run qat.py"

    model_path  = cfg["model_path"]
    output_path = cfg["output_path"]
    backend     = cfg.get("backend", "fbgemm")
    epochs      = cfg.get("qat_epochs", 3)
    lr          = cfg.get("qat_lr", 1e-4)
    input_shape = tuple(cfg.get("input_shape", [3, 112, 112]))
    num_classes = cfg.get("num_classes", 512)
    fuse        = cfg.get("fuse_patterns", None)

    print("=" * 60)
    print("  Edge AI — Quantization-Aware Training (QAT)")
    print("=" * 60)
    print(f"  Backend     : {backend}")
    print(f"  Epochs      : {epochs}")
    print(f"  Source      : {model_path}")
    print(f"  Output      : {output_path}")
    print("=" * 60)

    # 1 — load
    model = load_model(model_path)
    size_fp32 = model_size_mb(model)
    print(f"\n  Model size (FP32): {size_fp32:.2f} MB")

    # 2 — prepare
    prepared = prepare_for_qat(model, backend=backend, fuse_patterns=fuse)

    # 3 — simulated QAT loop
    loader = make_dummy_loader(
        input_shape=input_shape,
        num_classes=num_classes,
    )
    trained = run_qat_loop(prepared, loader, epochs=epochs, lr=lr)

    # 4 — convert
    int8_model = convert_qat_model(trained)

    # 5 — report & save
    size_int8 = model_size_mb(int8_model)
    reduction = (1 - size_int8 / size_fp32) * 100
    print(f"\n  Model size (INT8): {size_int8:.2f} MB "
          f"(reduced by {reduction:.1f}%)")

    save_model(int8_model, output_path)
    print("\n[qat] Pipeline complete.")
    print("=" * 60)
    return int8_model


if __name__ == "__main__":
    cfg = sys.argv[1] if len(sys.argv) > 1 else "configs/quantization.yaml"
    run_qat(config_path=cfg)