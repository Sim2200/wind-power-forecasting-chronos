"""The three figures behind the EX-03 "how solid is the reversal" section, drawn from the JSON files, no compute:
docs/figures/ex03_weekly.png (test MASE per week at H = 36 and 64), ex03_bootstrap.png (paired bootstrap difference to zero-shot
Chronos with its 95% interval, validation and test) and ex03_periods.png (MASE on the held-out periods: fold 3's test days 146 to
171, fold 2's test days 171 to 196 and the grid's test days 196 to 245; a model is drawn where it has a valid score), plus
ex05_regime.png (EX-05: the week's from-scratch minus zero-shot MASE difference against the week's farm ramp rate, every week
of the three held-out periods, from results/ex05_regime.json).

    python scripts/analysis/plot_findings.py [--results results] [--figures docs/figures]
"""
from __future__ import annotations

import argparse
import functools
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_LOG = logging.getLogger(__name__)

# the grid palette (plot_grid.py), validated for colour-vision deficiency; zero-shot and persistence are the references
COLORS = {"patchtst_100": "#2a78d6", "lstm_100": "#1baf7a", "chronos_ft_100": "#eda100", "chronos_lora_100": "#e87ba4",
          "chronos_zeroshot": "#008300", "persistence": "#6b6a63"}
HATCH = {"chronos_base_ft_100": ("#eda100", "//")}  # the base model shares the fine-tune hue; the hatch carries its identity
MARKERS = {"patchtst_100": "o", "lstm_100": "D", "chronos_ft_100": "^", "chronos_lora_100": "v", "chronos_zeroshot": "*", "persistence": "x"}
LABELS = {"patchtst_100": "PatchTST (quantile), 100%", "lstm_100": "LSTM, 100%", "chronos_ft_100": "Chronos-small, full fine-tune, 100%",
          "chronos_lora_100": "Chronos-small, LoRA r8, 100%", "chronos_zeroshot": "Chronos-small, zero-shot", "persistence": "Persistence", "chronos_base_ft_100": "Chronos-base, full fine-tune, 100%"}
INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#e1e0d9"
HORIZONS = ("36", "64")
FOLD_DAYS = {2: "171 to 196", 3: "146 to 171"}

# fold records: {model key: results file stem}; fold 2 tests days 171 to 196 (the grid's validation days), fold 3 days 146 to 171,
# where only zero-shot Chronos is valid (the fine-tunes trained on those days)
FOLDS = {3: {"patchtst_100": "fold3_patchtst_100pct", "lstm_100": "fold3_lstm_100pct", "chronos_zeroshot": "fold3_chronos_zeroshot",
             "persistence": "fold3_persistence"},
         2: {"patchtst_100": "fold2_patchtst_100pct", "lstm_100": "fold2_lstm_100pct", "chronos_ft_100": "fold2_chronos_ft_100pct",
             "chronos_lora_100": "fold2_chronos_lora_100pct", "chronos_base_ft_100": "fold2_chronos_base_ft_100pct",
             "chronos_zeroshot": "fold2_chronos_zeroshot", "persistence": "fold2_persistence"}}
PERIOD_MODELS = ("patchtst_100", "lstm_100", "chronos_ft_100", "chronos_lora_100", "chronos_base_ft_100", "chronos_zeroshot", "persistence")
GRID_SEEDS = {"patchtst_100": "ex_patchtst_100pct_seeds", "lstm_100": "ex_lstm_100pct_seeds", "chronos_ft_100": "ex_chronos_ft_100pct_seeds",
              "chronos_lora_100": "ex_chronos_lora_100pct_seeds"}
GRID_SINGLE = {"chronos_zeroshot": "ex_chronos_zeroshot_test", "chronos_base_ft_100": "chronos_ft_base_100pct_nan_g2_test",
               "persistence": "baseline_persistence_test"}


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9)


def weekly(breakdown: dict, out: Path) -> None:
    weeks = breakdown["weeks"]
    n = len(weeks["chronos_zeroshot"]["64"])
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(11, 3.8), sharey=True)
    x = list(range(1, n + 1))
    for ax, h in zip(axes, HORIZONS):
        for model, color in COLORS.items():
            style = "--" if model == "chronos_zeroshot" else ":" if model == "persistence" else "-"
            ax.plot(x, weeks[model][h], color=color, linestyle=style, marker=MARKERS[model], markersize=5 if model != "chronos_zeroshot" else 8,
                    linewidth=1.8, label=LABELS[model])
        ax.set_title(f"H = {h}", fontsize=10, color=INK, loc="left")
        ax.set_xticks(x)
        ax.set_xlabel(f"test week ({breakdown['week_days']} days each)", color=MUTED, fontsize=9)
        _style(ax)
    axes[0].set_ylabel("test MASE (mean over seeds)", color=MUTED, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Test MASE per week: zero-shot Chronos and persistence win the calm weeks (5 and 6, wind under 3.5 m/s)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    _LOG.info("-> %s", out)


def bootstrap(breakdown: dict, out: Path) -> None:
    boot = breakdown["bootstrap"]
    models = [m for m in COLORS if m != "chronos_zeroshot"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, period in zip(axes, ("val", "test")):
        for j, h in enumerate(("6", "36", "64")):
            for i, model in enumerate(models):
                stat = boot[period][model][h]
                y = j * (len(models) + 1) + i
                lo, hi = stat["diff_ci"]
                ax.errorbar(stat["diff_vs_zeroshot"], y, xerr=[[stat["diff_vs_zeroshot"] - lo], [hi - stat["diff_vs_zeroshot"]]], color=COLORS[model],
                            marker=MARKERS[model], markersize=6, linewidth=1.8, capsize=3, label=LABELS[model] if (j == 0 and period == "val") else None)
        ax.axvline(0, color=COLORS["chronos_zeroshot"], linestyle="--", linewidth=1.4)
        ticks = [j * (len(models) + 1) + (len(models) - 1) / 2 for j in range(3)]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"H = {h}" for h in ("6", "36", "64")])
        ax.invert_yaxis()
        ax.set_title({"val": "validation (days 171 to 196)", "test": "test (days 196 to 245)"}[period], fontsize=10, color=INK, loc="left")
        ax.set_xlabel("MASE difference to zero-shot Chronos (negative: better), 95% bootstrap interval", color=MUTED, fontsize=8.5)
        _style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle(f"Paired difference to zero-shot Chronos, {breakdown['bootstrap_resamples']} resamples of the forecast origins "
                 f"({breakdown['bootstrap_seed_runs']})", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    _LOG.info("-> %s", out)


def _fold(fold: int, results: Path, model: str, h: str) -> tuple[float, float | None] | None:
    """Fold test MASE at `h`: mean ± std over the seed files present (seed 2021 has no suffix), std None for one seed, None
    when the model has no score on the fold."""
    values = []
    for suffix in ("", "_s2021", "_s2022", "_s2023"):  # fold 2's first seed has no suffix
        path = results / f"{FOLDS[fold].get(model, '-')}{suffix}_test.json"
        if path.exists():
            values.append(json.loads(path.read_text())[h]["mase"])
    if not values:
        return None
    mean = sum(values) / len(values)
    std = (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5 if len(values) > 1 else None
    return mean, std


def _grid_test(results: Path, model: str, h: str) -> tuple[float, float | None] | None:
    if model in GRID_SINGLE:
        path = results / f"{GRID_SINGLE[model]}.json"
        return (json.loads(path.read_text())[h]["mase"], None) if path.exists() else None
    stat = json.loads((results / f"{GRID_SEEDS[model]}.json").read_text())["test"][h]["mase"]
    return stat["mean"], stat["std"]


def periods_figure(results: Path, out: Path) -> None:
    models = list(PERIOD_MODELS)
    periods = tuple((f"fold {n} test\ndays {FOLD_DAYS[n]}", functools.partial(_fold, n)) for n in sorted(FOLDS, reverse=True)
                    if any(_fold(n, results, m, "64") for m in models)) + (("grid test\ndays 196 to 245", _grid_test),)
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(13, 4.2), sharey=True)
    width = 0.8 / len(models)
    for ax, h in zip(axes, HORIZONS):
        for p, (title, score) in enumerate(periods):
            for i, model in enumerate(models):
                stat = score(results, model, h)
                if stat is None:
                    continue
                mean, std = stat
                x = p + (i - (len(models) - 1) / 2) * width
                color, hatch = HATCH.get(model, (COLORS.get(model), None))
                ax.bar(x, mean, width * 0.9, color=color, hatch=hatch, edgecolor="white" if hatch else color, linewidth=0.6, yerr=std, capsize=2,
                       ecolor=INK, label=LABELS[model] if (p == len(periods) - 1 and h == HORIZONS[0]) else None)
                ax.annotate(f"{mean:.3f}", (x, mean + (std or 0)), textcoords="offset points", xytext=(0, 2), ha="center", fontsize=5.8,
                            color=MUTED, rotation=90, va="bottom")
        ax.set_xticks(range(len(periods)))
        ax.set_xticklabels([t for t, _ in periods], fontsize=9)
        ax.set_title(f"H = {h}", fontsize=10, color=INK, loc="left")
        ax.set_ylim(0.4, 0.82)
        _style(ax)
    axes[0].set_ylabel("MASE on the held-out period", color=MUTED, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.14))
    fig.suptitle("Held-out periods side by side (bars: mean over seeds where several ran, whiskers: std; a model is drawn where its "
                 "score is valid)", x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    _LOG.info("-> %s", out)


PERIOD_MARKERS = {"fold3_test": ("^", "fold 3 test (days 146 to 171)"), "fold2_test": ("s", "fold 2 test (days 171 to 196)"),
                  "grid_test": ("o", "grid test (days 196 to 245)")}


def regime_figure(regime: dict, out: Path) -> None:
    """Weekly MASE difference to zero-shot against the week's ramp rate: colour is the model, marker shape the period."""
    models = ("patchtst_100", "lstm_100")
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(11, 4.0), sharey=True)
    train_ramp = sum(rec["train"]["ramp_kw"] for rec in regime["periods"].values()) / len(regime["periods"])
    for ax, h in zip(axes, HORIZONS):
        for period, (marker, plabel) in PERIOD_MARKERS.items():
            rec = regime["periods"][period]
            ramp = [w["ramp_kw"] for w in rec["weather"]]
            for model in models:
                diff = [a - b for a, b in zip(rec["mase"][model][h], rec["mase"]["chronos_zeroshot"][h])]
                ax.scatter(ramp, diff, s=55, marker=marker, color=COLORS[model], edgecolor="white", linewidth=0.8, zorder=3,
                           label=f"{LABELS[model]}, {plabel}" if h == HORIZONS[0] else None)
        ax.axhline(0, color=COLORS["chronos_zeroshot"], linestyle="--", linewidth=1.4)
        ax.axvline(train_ramp, color=MUTED, linestyle=":", linewidth=1.2)
        ax.annotate("training-period\nramp rate", (train_ramp, ax.get_ylim()[1] if ax.get_ylim()[1] > 0.1 else 0.15), xytext=(-4, -2),
                    textcoords="offset points", ha="right", va="top", fontsize=8, color=MUTED)
        corr = regime["correlations"]["patchtst_100"][h]["spearman_ramp"], regime["correlations"]["lstm_100"][h]["spearman_ramp"]
        ax.set_title(f"H = {h}   (Spearman with ramp rate: PatchTST {corr[0]:+.2f}, LSTM {corr[1]:+.2f})", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("week's farm ramp rate: mean |change of farm-mean power| per 10 min (kW)", color=MUTED, fontsize=9)
        _style(ax)
    axes[0].set_ylabel("MASE difference to zero-shot Chronos\n(negative: from-scratch model better)", color=MUTED, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.14))
    fig.suptitle("Week by week over three held-out periods: the from-scratch models tend to beat zero-shot Chronos in volatile weeks "
                 "and lose in calm ones (a tendency, not a rule)", x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    _LOG.info("-> %s", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="docs/figures")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    results, figures = Path(a.results), Path(a.figures)
    figures.mkdir(parents=True, exist_ok=True)
    breakdown = json.loads((results / "ex03_test_breakdown.json").read_text())
    weekly(breakdown, figures / "ex03_weekly.png")
    bootstrap(breakdown, figures / "ex03_bootstrap.png")
    periods_figure(results, figures / "ex03_periods.png")
    regime_path = results / "ex05_regime.json"
    if regime_path.exists():
        regime_figure(json.loads(regime_path.read_text()), figures / "ex05_regime.png")


if __name__ == "__main__":
    main()
