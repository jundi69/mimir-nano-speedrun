"""Parameters and training FLOPs per token for each width, from the same formula train_hrm.py logs.

    python tools/flops.py
    python tools/flops.py --widths 512 1024 --bp 18

Estimates only: matrix work, attention excluded, head counted for every token.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_hrm import Hyperparameters, flops_per_token, intermediate_size  # noqa: E402


def param_count(hp: Hyperparameters) -> int:
    d, inter = hp.hidden_size, intermediate_size(hp)
    per_stack = hp.layers_per_stack * (5 * d * d + 3 * d * inter) + (5 * d * d if hp.injection == "cross" else 0)
    return 2 * per_stack + 2 * hp.vocab_size * d  # H and L stacks, untied embedding and head


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", type=int, nargs="+", default=[256, 512, 768, 1024])
    parser.add_argument("--bp", type=int, nargs="+", default=[5, 18])
    parser.add_argument("--injection", default="add")
    args = parser.parse_args()
    print("width  heads  params      " + "  ".join(f"GFLOP/token bp={bp}" for bp in args.bp))
    for width in args.widths:
        hp = replace(Hyperparameters(), hidden_size=width, num_heads=width // 128, injection=args.injection)
        cols = "  ".join(f"{flops_per_token(hp, bp) / 1e9:17.2f}" for bp in args.bp)
        print(f"{width:5d}  {hp.num_heads:5d}  {param_count(hp) / 1e6:7.1f}M  {cols}")


if __name__ == "__main__":
    main()
