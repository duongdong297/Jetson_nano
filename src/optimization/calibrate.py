import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# Dummy calibration data factory

def make_dummy_calibration_loader(
    num_samples: int = 128,
    input_shape: tuple = (3, 112, 112),
    batch_size: int = 16,
) -> DataLoader:
    data   = torch.rand(num_samples, *input_shape)  # uniform noise in [0,1]
    dataset = TensorDataset(data)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    print(f"[calibrate] Dummy loader: {num_samples} samples, "
          f"batch={batch_size}, shape={input_shape}")
    return loader


# Activation range collection

def collect_activation_ranges(
    model: nn.Module,
    loader: DataLoader,
    num_batches: int = 32,
) -> None:
    model.eval()
    processed = 0

    with torch.no_grad():
        for batch in loader:
            if processed >= num_batches:
                break

            # Accept both plain tensors and (tensor, label) / (tensor,) tuples
            x = batch[0] if isinstance(batch, (list, tuple)) else batch

            model(x)
            processed += 1

            if processed % 8 == 0 or processed == num_batches:
                print(f"  [calibrate] Processed {processed}/{num_batches} batches")

    print(f"[calibrate] Activation ranges collected over {processed} batches.")


# High-level calibration entry point

def calibrate_model(
    prepared_model: nn.Module,
    loader: DataLoader | None = None,
    num_batches: int = 32,
    input_shape: tuple = (3, 112, 112),
) -> nn.Module:
    print("[calibrate] Starting INT8 static calibration ...")

    if loader is None:
        print("[calibrate] No loader provided — using synthetic calibration data.")
        loader = make_dummy_calibration_loader(input_shape=input_shape)

    # Step 1 — collect activation statistics
    collect_activation_ranges(prepared_model, loader, num_batches=num_batches)

    # Step 2 — freeze observers → fuse into scale/zero-point → swap to INT8 ops
    int8_model = torch.quantization.convert(prepared_model, inplace=False)
    int8_model.eval()

    print("[calibrate] Model converted to static INT8.")
    return int8_model


# Observer summary (diagnostic helper)

def print_observer_ranges(model: nn.Module) -> None:
    print("\n[calibrate] Observer activation ranges:")
    print(f"  {'Module':<45} {'Min':>10} {'Max':>10}")
    print("  " + "-" * 67)

    found = False
    for name, module in model.named_modules():
        # MinMaxObserver and HistogramObserver both expose min_val / max_val
        min_v = getattr(module, "min_val", None)
        max_v = getattr(module, "max_val", None)
        if min_v is not None and isinstance(min_v, torch.Tensor) and min_v.numel() == 1:
            print(f"  {name:<45} {min_v.item():>10.4f} {max_v.item():>10.4f}")
            found = True

    if not found:
        print("  (no observers found — model may not be prepared yet)")
    print()