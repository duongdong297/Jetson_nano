
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import yaml
import os
import sys
from modelling.arcface import MobileFacenet
from src.common.utils import count_parameters, measure_sparsity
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
    print(f"[save_model] Pruned model saved to '{path}'")


# Core pruning logic

def apply_pruning(model: nn.Module, amount: float) -> nn.Module:
  
    if not (0.0 <= amount <= 1.0):
        raise ValueError(f"pruning_amount must be in [0, 1], got {amount}")

    conv_layers_pruned = 0

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            # Step 1 — register L1 unstructured mask
            prune.l1_unstructured(module, name="weight", amount=amount)
            # Step 2 — make zeros permanent; remove reparameterization hooks
            prune.remove(module, name="weight")
            conv_layers_pruned += 1
            print(f"  [pruned] {name} (Conv2d, out_channels={module.out_channels})")

    if conv_layers_pruned == 0:
        print("[apply_pruning] Warning: no Conv2d layers found — model unchanged.")
    else:
        print(f"[apply_pruning] Pruned {conv_layers_pruned} Conv2d layer(s) "
              f"with amount={amount:.0%}")

    return model


# Pipeline entry point

def run_pipeline(config_path: str = "configs/pruning.yaml") -> None:
   
    # 1. Load configuration
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as fh:
        cfg = yaml.safe_load(fh)

    model_path    = cfg["model_path"]
    output_path   = cfg["output_path"]
    pruning_amount = float(cfg["pruning_amount"])

    print("=" * 60)
    print("  Edge AI — Model Pruning Pipeline (Jetson Nano)")
    print("=" * 60)
    print(f"  Config        : {config_path}")
    print(f"  Source model  : {model_path}")
    print(f"  Output path   : {output_path}")
    print(f"  Pruning amount: {pruning_amount:.0%}")
    print("=" * 60)

    # 2. Load model + baseline metrics
    model = load_model(model_path)

    params_before   = count_parameters(model)
    sparsity_before = measure_sparsity(model)

    print(f"\n[Before pruning]")
    print(f"  Total parameters : {params_before:,}")
    print(f"  Weight sparsity  : {sparsity_before:.2%}")

    # 3. Apply pruning
    print("\n[Applying L1 unstructured pruning ...]")
    model = apply_pruning(model, amount=pruning_amount)

    # 4. Report metrics after pruning
    params_after   = count_parameters(model)
    sparsity_after = measure_sparsity(model)

    nonzero_after  = sum(
        int((p != 0).sum()) for p in model.parameters()
    )

    print(f"\n[After pruning]")
    print(f"  Total parameters        : {params_after:,}")
    print(f"  Non-zero parameters     : {nonzero_after:,}")
    print(f"  Parameters zeroed out   : {params_after - nonzero_after:,} "
          f"({(params_after - nonzero_after) / params_after:.2%})")
    print(f"  Weight sparsity         : {sparsity_after:.2%}  "
          f"(was {sparsity_before:.2%})")
    print()

    # 5. Save pruned model
    save_model(model, output_path)
    print("\n[Pipeline complete]")
    print("=" * 60)


# CLI entry point

if __name__ == "__main__":
    config = sys.argv[1] if len(sys.argv) > 1 else "configs/pruning.yaml"
    run_pipeline(config_path=config)