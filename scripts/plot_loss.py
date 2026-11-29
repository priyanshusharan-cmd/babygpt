"""Plot train and val loss from a run's log.csv.

Usage:
    python scripts/plot_loss.py out/shakespeare/log.csv reports/shakespeare_loss.png
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files without needing a display
import matplotlib.pyplot as plt  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot losses from log.csv.")
    parser.add_argument("log_csv")
    parser.add_argument("out_png")
    parser.add_argument("--vocab", type=int, default=None, help="draw the ln(vocab) start line")
    args = parser.parse_args(argv)

    rows = list(csv.DictReader(open(args.log_csv)))
    steps = [int(r["step"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.plot(steps, [float(r["train_loss"]) for r in rows], label="train", lw=2)
    ax.plot(steps, [float(r["val_loss"]) for r in rows], label="val", lw=2)
    if args.vocab:
        ax.axhline(math.log(args.vocab), ls="--", lw=1, color="gray")
        ax.annotate(f"ln({args.vocab})", (steps[-1], math.log(args.vocab)), ha="right", va="bottom")
    ax.set_xlabel("step")
    ax.set_ylabel("cross-entropy loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    Path(args.out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png)
    print(f"saved {args.out_png}")


if __name__ == "__main__":
    main()
