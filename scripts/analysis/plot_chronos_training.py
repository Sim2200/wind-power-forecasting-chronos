"""EX-06: Chronos fine-tuning training loss per 50 optimizer steps, from results/ex06_chronos_train_loss.json.

Three panels. (a) The grid's full fine-tune and LoRA r8 at 5 / 25 / 100% of the training data, lr 1e-5, 1000 steps;
the three seeds of a cell logged the same loss (the full fine-tune to the last digit, LoRA within 1e-4), so one line
per cell. (b) The recipe check at 5%: the paper's lr 1e-3, then 1e-4 and 1e-5, and 5000 steps at 100%: the loss
falls fastest at 1e-3 and that model scores worst, the fine-tune at 1e-5 barely moves and scores best among them.
(c) The from-scratch control: the same architecture from random weights at lr 1e-3 and 1e-5 starts at 7 to 8 and
never reaches the pretrained model's starting loss. Legend labels carry the validation MASE at H = 64 of each run
(the zero-shot model: 0.698). Loss is the token cross-entropy of Chronos' train.py, mean over the logging interval;
train.py has no validation loop, so there is no validation curve (the checkpoint is scored once by wpf.chronos_eval).

    python scripts/analysis/plot_chronos_training.py [--results results] [--out docs/figures/ex06_chronos_training.png]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, RED, GREY = "#2A7F9E", "#D08A00", "#5B8C5A", "#B5473A", "#777777"


def val_mase(results: Path, name: str, seeds: str | None = None) -> str:
    """' (val 0.733)' from the seed summary or the run record, '' when neither is there."""
    for path, picker in ((results / f"{seeds}.json", lambda d: d["val"]["64"]["mase"]["mean"]),
                         (results / f"{name}.json", lambda d: d["val"]["64"]["mase"])):
        if seeds is None and path.name == f"{seeds}.json":
            continue
        if path.exists():
            try:
                return f" (val {picker(json.loads(path.read_text())):.3f})"
            except (KeyError, TypeError):
                continue
    return ""


def line(ax, runs: dict, name: str, label: str, colour: str, **kw) -> None:
    r = runs.get(name)
    if r is None:
        return
    ax.plot(r["step"], r["loss"], color=colour, label=label, lw=1.6, **kw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures/ex06_chronos_training.png"))
    a = ap.parse_args()
    runs = json.loads((a.results / "ex06_chronos_train_loss.json").read_text())["runs"]
    zero = val_mase(a.results, "ex_chronos_zeroshot")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    ax = axes[0]
    for pct, colour in ((5, BLUE), (25, ORANGE), (100, GREEN)):
        line(ax, runs, f"ex_chronos_ft_{pct}pct_s2021", f"full fine-tune {pct}%" + val_mase(a.results, f"ex_chronos_ft_{pct}pct_s2021", f"ex_chronos_ft_{pct}pct_seeds"), colour)
        line(ax, runs, f"ex_chronos_lora_{pct}pct_s2021", f"LoRA r8 {pct}%" + val_mase(a.results, f"ex_chronos_lora_{pct}pct_s2021", f"ex_chronos_lora_{pct}pct_seeds"), colour, ls="--")
    ax.set_title(f"(a) grid recipe: lr 1e-5, 1000 steps, batch 32\nzero-shot{zero}")
    ax.set_ylim(4.25, 4.65)

    ax = axes[1]
    line(ax, runs, "chronos_ft_5pct_nan", "lr 1e-3 (paper), 5%" + val_mase(a.results, "chronos_ft_5pct_nan"), RED)
    line(ax, runs, "chronos_ft_5pct_lr1e-4_nan", "lr 1e-4, 5%" + val_mase(a.results, "chronos_ft_5pct_lr1e-4_nan"), ORANGE)
    line(ax, runs, "chronos_ft_5pct_lr1e-5_nan", "lr 1e-5, 5% (grid recipe)" + val_mase(a.results, "chronos_ft_5pct_lr1e-5_nan"), BLUE)
    line(ax, runs, "chronos_ft_100pct_lr1e-5_nan_5k", "lr 1e-5, 100%, 5000 steps" + val_mase(a.results, "chronos_ft_100pct_lr1e-5_nan_5k"), GREEN)
    line(ax, runs, "chronos_ft_100pct_lr1e-5_nan", "lr 1e-5, 100%, 1000 steps" + val_mase(a.results, "chronos_ft_100pct_lr1e-5_nan"), GREEN, ls="--")
    ax.set_title("(b) recipe check at 5%: lower loss, worse forecast")
    ax.set_xscale("log")

    ax = axes[2]
    line(ax, runs, "chronos_scratch_5pct_lr1e-3_nan", "random init, lr 1e-3" + val_mase(a.results, "chronos_scratch_5pct_lr1e-3_nan"), RED)
    line(ax, runs, "chronos_scratch_5pct_lr1e-5_nan", "random init, lr 1e-5" + val_mase(a.results, "chronos_scratch_5pct_lr1e-5_nan"), ORANGE)
    line(ax, runs, "chronos_ft_5pct_lr1e-5_nan", "pretrained, lr 1e-5" + val_mase(a.results, "chronos_ft_5pct_lr1e-5_nan"), BLUE)
    ax.set_title("(c) control: random init, same recipe, 5%")

    for ax in axes:
        ax.set_xlabel("optimizer step")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
    axes[0].set_ylabel("training loss (token cross-entropy)")
    fig.suptitle("Fine-tuning Chronos-T5-small on SDWPF: the pretrained model starts near its floor; what lowers the loss faster scores worse on validation", fontsize=11)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(a.out)


if __name__ == "__main__":
    main()
