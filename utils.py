import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def measure_sparsity(model: nn.Module) -> float:
    total_elements  = 0
    zero_elements   = 0

    for param in model.parameters():
        total_elements += param.numel()
        zero_elements  += int((param == 0).sum())

    if total_elements == 0:
        return 0.0

    return zero_elements / total_elements


def layer_sparsity_report(model: nn.Module) -> dict:
    report = {}

    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if weight is None or not isinstance(weight, torch.Tensor):
            continue

        total = weight.numel()
        zeros = int((weight == 0).sum())
        report[name] = zeros / total if total > 0 else 0.0

    return report


def print_layer_sparsity(model: nn.Module) -> None:
    report = layer_sparsity_report(model)

    if not report:
        print("[print_layer_sparsity] No weight-bearing layers found.")
        return

    col_width = max(len(k) for k in report) + 2
    header    = f"{'Layer':<{col_width}}  {'Sparsity':>10}  {'Status':>10}"
    print(header)
    print("-" * len(header))

    for layer_name, sparsity in report.items():
        status = "pruned" if sparsity > 0 else "dense"
        print(f"{layer_name:<{col_width}}  {sparsity:>9.2%}  {status:>10}")