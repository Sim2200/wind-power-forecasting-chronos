"""Train and validation loss per epoch for the from-scratch models in the grid (PatchTST quantile and LSTM).

Reads the `history` list of each `results/ex_<model>_<pct>pct_s<seed>.json` record (one row per epoch: train loss,
validation loss on the shared windows, learning rate) and draws a 2 x 3 panel, models by rows and training
fractions by columns, three seeds per panel, with the kept epoch (best validation loss) marked. Early stopping
means the curves end at different epochs. Loss is the pinball loss over nine quantiles on scaled kW, so it is
comparable across panels but not to MASE.

Usage:
    python scripts/analysis/plot_training_curves.py [--out docs/figures/ex03_training_curves.png]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = (("patchtst", "PatchTST (quantile)"), ("lstm", "LSTM"))
FRACTIONS = (5, 25, 100)
SEEDS = (2021, 2022, 2023)
COLOURS = ("#2A7F9E", "#D08A00", "#5B8C5A")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures/ex03_training_curves.png"))
    a = ap.parse_args()
    fig, axes = plt.subplots(len(MODELS), len(FRACTIONS), figsize=(13, 6.5), sharey="row")
    for r, (key, label) in enumerate(MODELS):
        for c, pct in enumerate(FRACTIONS):
            ax = axes[r, c]
            for seed, colour in zip(SEEDS, COLOURS):
                path = a.results / f"ex_{key}_{pct}pct_s{seed}.json"
                if not path.exists():
                    continue
                d = json.loads(path.read_text())
                ep = [h["epoch"] for h in d["history"]]
                ax.plot(ep, [h["train_loss"] for h in d["history"]], color=colour, lw=1.2, ls="--", alpha=0.8)
                ax.plot(ep, [h["val_loss"] for h in d["history"]], color=colour, lw=1.8, label=f"seed {seed}")
                b = d["best_epoch"]
                ax.plot(b, d["history"][b - 1]["val_loss"], "o", color=colour, ms=6)
            ax.set_title(f"{label}, {pct}% of train ({'7' if pct == 5 else '33' if pct == 25 else '134'} turbines)", fontsize=10)
            ax.set_xlabel("epoch")
            if c == 0:
                ax.set_ylabel("pinball loss (scaled)")
            ax.grid(alpha=0.3)
    axes[0, 0].plot([], [], color="grey", ls="--", label="train")
    axes[0, 0].plot([], [], color="grey", label="validation")
    axes[0, 0].plot([], [], "o", color="grey", label="kept epoch")
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.suptitle("Training from scratch: validation loss stops improving within a few epochs; early stopping keeps the best one", fontsize=11)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(a.out)


if __name__ == "__main__":
    main()
