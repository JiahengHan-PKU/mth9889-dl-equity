"""Smoke-check the MTH9889 environment: key imports and the available torch accelerator."""
import importlib

PACKAGES = [
    "numpy", "pandas", "scipy", "statsmodels", "linearmodels", "arch", "sklearn", "xgboost",
    "lightgbm", "pypfopt", "cvxpy", "skfolio", "torch", "torch_geometric", "transformers",
    "lightning", "tabpfn", "hydra", "bottleneck", "eqdl",
]


def main() -> None:
    """Import each package, print its version, and report the torch device."""
    for name in PACKAGES:
        mod = importlib.import_module(name)
        print(f"{name:<16} {getattr(mod, '__version__', 'ok')}")
    import torch

    if torch.cuda.is_available():
        device = f"cuda ({torch.cuda.get_device_name(0)})"
    elif torch.backends.mps.is_available():
        device = "mps (Apple GPU)"
    else:
        device = "cpu"
    print(f"torch device     {device}")


if __name__ == "__main__":
    main()
