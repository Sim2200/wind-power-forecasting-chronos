"""EX-03: the grid's numbers in one place for the analysis (tables, curves, cost).

Reads results/ex_grid.json (one row per cell, written by wpf.grid collect), the seed summaries results/ex_<model>_<pct>pct_seeds.json,
the Chronos-T5-base runs of CF-03 and CF-06 (validation and, where it was scored, test), and returns one row per
(model, fraction): mean and std over seeds of MASE, WQL and MAE at H = 6 / 36 / 64 on validation and test, plus the mean
SU, trainable parameters, train and inference seconds of the cells.

    python -m wpf.grid_report [--results results] [--out docs/analysis/ex03_tables.md] [--job NAME=JOBID ...]

The SU of a base run comes from sacct on the record's slurm_job_id; the CF-03 records predate that field, so their job ids are
given with --job (BASE_JOBS holds them). Run it on Zaratan for the SU column; elsewhere the column reads "–" for those runs.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from wpf import grid

_LOG = logging.getLogger(__name__)

HORIZONS = grid.HORIZONS
METRICS = ("mase", "wql", "mae")
# Display order and names; the grid models first, then the single-run references.
LABELS = {"patchtst": "PatchTST (quantile)", "patchtst_point": "PatchTST (point)", "lstm": "LSTM",
          "chronos_ft": "Chronos-small, full fine-tune", "chronos_lora": "Chronos-small, LoRA r8",
          "chronos_zeroshot": "Chronos-small, zero-shot", "chronos_base_ft": "Chronos-base, full fine-tune (2 GPUs)",
          "chronos_base_zeroshot": "Chronos-base, zero-shot",
          "chronos_ft_200": "Chronos-small, full fine-tune, 200 steps (CF-06)",
          "chronos_ft_500": "Chronos-small, full fine-tune, 500 steps (CF-06)", "persistence": "Persistence", "seasonal_naive": "Seasonal naive (1 day)",
          "patchtst_per_horizon": "PatchTST (quantile), one model per horizon (PT-03, lr 1e-4)",
          "patchtst_shared_lr1e-4": "PatchTST (quantile), shared head, same recipe (PT-03, lr 1e-4)"}
PER_HORIZON_RUNS = {"6": "pt03_100pct_h6", "36": "pt03_100pct_h36"}  # the paper's practice, one model per horizon; H = 64 is the shared head
SHARED_LR1E4_RUN = "pt03_100pct"  # the shared head trained with the same lr 1e-4 recipe, the per-horizon rows' pair
BASE_RUNS = {  # CF-03 and CF-06 records outside the grid: (model key, fraction, record name of seed 2021); test exists only where PERIODS had it
    ("chronos_base_zeroshot", None): "chronos_base_zeroshot_nan",
    ("chronos_base_ft", 5): "chronos_ft_base_5pct_nan_g2",
    ("chronos_base_ft", 100): "chronos_ft_base_100pct_nan_g2",
    ("chronos_ft_200", 5): "chronos_ft_5pct_lr1e-5_nan_200",  # CF-06 step sweep: the grid's 5% recipe stopped early
    ("chronos_ft_500", 5): "chronos_ft_5pct_lr1e-5_nan_500",
}


# EX-05 seed summaries (wpf.seed_summary over seeds 2021, 2022, 2023) for the rows that first ran once; a row whose summary is
# present shows mean ± std and n = 3, its cost stays the seed-2021 job's
BASE_SEEDS = {"chronos_ft_base_100pct_nan_g2": "chronos_ft_base_100pct_nan_g2_seeds", "chronos_ft_5pct_lr1e-5_nan_200": "chronos_ft_5pct_lr1e-5_nan_200_seeds",
              "chronos_ft_5pct_lr1e-5_nan_500": "chronos_ft_5pct_lr1e-5_nan_500_seeds"}
PER_HORIZON_SEEDS = {"6": "pt03_100pct_h6_seeds", "36": "pt03_100pct_h36_seeds"}
SHARED_LR1E4_SEEDS = "pt03_100pct_seeds"
BASE_JOBS = {"chronos_ft_base_5pct_nan_g2": "24123428"}  # the CF-03 job whose record has no id; the zero-shot record was rescored (val and test) in one job


def _stat(mean: float | None, std: float | None = None, n: int = 1) -> dict:
    return {"mean": mean, "std": std, "n": n}


def _period_from_summary(summary: dict, period: str) -> dict:
    return {h: {m: _stat(summary[period][h][m]["mean"], summary[period][h][m]["std"], summary[period][h][m]["n"])
                for m in METRICS if summary[period][h].get(m)} for h in HORIZONS}


def _period_from_scores(scores: dict) -> dict:
    return {h: {m: _stat(scores[h].get(m)) for m in METRICS if scores[h].get(m) is not None} for h in HORIZONS if h in scores}


def _train_su(train_seconds: float | None, billing: int | None) -> float | None:
    """SU spent on training alone: seconds x the allocation's billing weight (12 per V100) / 3600."""
    return None if train_seconds is None or billing is None else round(train_seconds * billing / 3600, 2)


def _mean(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 2) if values else None


def rows(results: str | Path = "results", jobs: dict[str, str] | None = None) -> list[dict]:
    """One row per (model, fraction): metrics (mean, std, n) per period and horizon, and the mean cost of its cells."""
    results = Path(results)
    jobs = {**BASE_JOBS, **(jobs or {})}
    table = json.loads((results / "ex_grid.json").read_text())
    out = []
    for model, spec in grid.MODELS.items():
        fractions = grid.FRACTIONS if spec.seeded else (None,)
        for pct in fractions:
            cells = [c for c in table["cells"] if c["model"] == model and c["pct"] == pct]
            if not cells:
                _LOG.warning("no cells for %s %s", model, pct)
                continue
            row = {"model": model, "label": LABELS[model], "pct": pct, "n_runs": len(cells),
                   "su": _mean([c["su"] for c in cells]), "trainable_parameters": cells[0]["trainable_parameters"],
                   "train_seconds": _mean([c["train_seconds"] for c in cells]),
                   "train_su": _mean([_train_su(c["train_seconds"], c["billing"]) for c in cells]),
                   "inference_seconds": _mean([c["inference_seconds"] for c in cells]), "gpus": 1}
            if spec.seeded:
                summary = json.loads((results / f"ex_{model}_{pct}pct_seeds.json").read_text())
                row["val"], row["test"] = _period_from_summary(summary, "val"), _period_from_summary(summary, "test")
            else:
                row["val"], row["test"] = _period_from_scores(cells[0]["val"]), _period_from_scores(cells[0]["test"])
            out.append(row)
    for (model, pct), name in BASE_RUNS.items():
        record = results / f"{name}.json"
        if not record.exists():
            _LOG.info("base run %s not there yet", name)
            continue
        rec = json.loads(record.read_text())
        row = {"model": model, "label": LABELS[model], "pct": pct, "n_runs": 1, "su": None, "train_su": None,
               "trainable_parameters": rec["parameters"]["trainable"], "train_seconds": rec.get("train_seconds"),
               "inference_seconds": rec.get("inference_seconds"), "gpus": 2 if "_g2" in name else 1}
        seeds = results / f"{BASE_SEEDS.get(name, '-')}.json"
        if seeds.exists():
            summary = json.loads(seeds.read_text())
            row["n_runs"] = len(summary["seeds"])
            for period in ("val", "test"):
                if period in summary:
                    row[period] = _period_from_summary(summary, period)
        else:
            for period in ("val", "test"):
                if period in rec:
                    row[period] = _period_from_scores(rec[period])
        job = jobs.get(name) or rec.get("slurm_job_id")
        if job:
            acct = grid.sacct(job)
            if acct:
                row["su"], row["train_su"] = acct["su"], _train_su(rec.get("train_seconds"), acct["billing"])
        out.append(row)
    out += per_horizon_rows(results)
    for b in table["baselines"]:
        out.append({"model": b["model"], "label": LABELS[b["model"]], "pct": None, "n_runs": 1, "su": 0.0, "train_su": 0.0, "trainable_parameters": 0,
                    "train_seconds": None, "inference_seconds": None, "gpus": 0,
                    "val": _period_from_scores(b["val"]), "test": _period_from_scores(b["test"])})
    return out


def per_horizon_rows(results: Path) -> list[dict]:
    """The PT-03 one-model-per-horizon runs (H = 6 and 36) and their shared-head pair at the same lr, as single-run rows
    without cost (they ran before the cost fields existed). The per-horizon row's H = 64 is empty: that model is the shared head."""
    rows_ = []
    files = {h: results / f"{name}.json" for h, name in PER_HORIZON_RUNS.items()}
    shared = results / f"{SHARED_LR1E4_RUN}.json"
    if not all(f.exists() for f in files.values()) or not shared.exists():
        _LOG.info("per-horizon runs not found under %s", results)
        return rows_
    blank = {"n_runs": 1, "su": None, "train_su": None, "train_seconds": None, "inference_seconds": None, "gpus": 1}
    row = {"model": "patchtst_per_horizon", "label": LABELS["patchtst_per_horizon"], "pct": 100, "trainable_parameters": None, **blank, "val": {}, "test": {}}
    for h, f in files.items():
        seeds = results / f"{PER_HORIZON_SEEDS[h]}.json"
        if seeds.exists():  # EX-05: three seeds per head
            summary = json.loads(seeds.read_text())
            row["n_runs"] = len(summary["seeds"])
            for period in ("val", "test"):  # the head's summary holds its own horizon only
                stats = summary[period][h]
                row[period][h] = {m: _stat(stats[m]["mean"], stats[m]["std"], stats[m]["n"]) for m in METRICS if stats.get(m)}
            continue
        rec = json.loads(f.read_text())
        for period in ("val", "test"):
            row[period][h] = _period_from_scores({h: rec[period][h]})[h]
    rows_.append(row)
    rec = json.loads(shared.read_text())
    shared_row = {"model": "patchtst_shared_lr1e-4", "label": LABELS["patchtst_shared_lr1e-4"], "pct": 100, "trainable_parameters": rec["parameters"],
                  **blank, "val": _period_from_scores(rec["val"]), "test": _period_from_scores(rec["test"])}
    seeds = results / f"{SHARED_LR1E4_SEEDS}.json"
    if seeds.exists():
        summary = json.loads(seeds.read_text())
        shared_row.update(n_runs=len(summary["seeds"]), val=_period_from_summary(summary, "val"), test=_period_from_summary(summary, "test"))
    rows_.append(shared_row)
    return rows_


def fmt(stat: dict | None, digits: int = 3) -> str:
    """`0.593 ± 0.001` for a seed mean, `0.593` for a single run, `–` when the metric does not exist."""
    if not stat or stat["mean"] is None:
        return "–"
    if stat["n"] > 1 and stat["std"] is not None:
        return f"{stat['mean']:.{digits}f} ± {stat['std']:.{digits}f}"
    return f"{stat['mean']:.{digits}f}"


def _pct(row: dict) -> str:
    return f"{row['pct']}%" if row["pct"] is not None else "–"


def metric_table(rows_: list[dict], period: str, metric: str) -> str:
    """Markdown: one line per row, the metric at H = 6 / 36 / 64 for one period."""
    digits = 0 if metric == "mae" else 3
    lines = [f"| model | train data | H = 6 | H = 36 | H = 64 |", "|---|---|---|---|---|"]
    for r in rows_:
        if period not in r or not r[period]:
            continue
        cells = [fmt(r[period].get(h, {}).get(metric), digits) for h in HORIZONS]
        lines.append(f"| {r['label']} | {_pct(r)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cost_table(rows_: list[dict]) -> str:
    """Markdown: SU per run, trainable parameters, train and inference seconds, next to validation and test MASE at H = 64."""
    lines = ["| model | train data | runs | SU per run | training SU | GPUs | trainable params | train s | inference s | val MASE H=64 | test MASE H=64 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows_:
        su = "–" if r["su"] is None else f"{r['su']:.2f}"
        train_su = "–" if r.get("train_su") is None else f"{r['train_su']:.2f}"
        params = "–" if r["trainable_parameters"] is None else f"{r['trainable_parameters'] / 1e6:.2f}M" if r["trainable_parameters"] else "0"
        train = "–" if r["train_seconds"] is None else f"{r['train_seconds']:.0f}"
        infer = "–" if r["inference_seconds"] is None else f"{r['inference_seconds']:.0f}"
        val = fmt(r.get("val", {}).get("64", {}).get("mase"))
        test = fmt(r.get("test", {}).get("64", {}).get("mase"))
        lines.append(f"| {r['label']} | {_pct(r)} | {r['n_runs']} | {su} | {train_su} | {r['gpus']} | {params} | {train} | {infer} | {val} | {test} |")
    return "\n".join(lines)


# EX-06: the training recipe of each grid model, from its config and records. The from-scratch models (wpf.train_sdwpf) train
# on every window of the training fraction at the given stride, one epoch being one pass, and keep the epoch with the lowest
# validation loss; the Chronos runs (Chronos' scripts/training/train.py) sample windows for a fixed number of optimizer steps.
FROM_SCRATCH = ("patchtst", "patchtst_point", "lstm")
CHRONOS_TRAINED = ("chronos_ft", "chronos_lora")


def training_rows(results: str | Path = "results") -> list[dict]:
    """One row per trained (model, fraction): optimizer, learning rate and schedule, batch, windows or steps per run, the
    stopping rule, and from the three seed records the kept epoch, epochs run and training seconds (min-max over seeds)."""
    results = Path(results)
    out = []
    for model in FROM_SCRATCH + CHRONOS_TRAINED:
        for pct in grid.FRACTIONS:
            recs = [json.loads(f.read_text()) for f in sorted(results.glob(f"ex_{model}_{pct}pct_s[0-9][0-9][0-9][0-9].json"))]
            if not recs:
                _LOG.warning("no records for %s %s", model, pct)
                continue
            row = {"model": model, "label": LABELS[model], "pct": pct, "n_runs": len(recs),
                   "train_seconds": (min(r["train_seconds"] for r in recs), max(r["train_seconds"] for r in recs))}
            if model in FROM_SCRATCH:
                cfg = recs[0]["config"]
                row.update(optimizer="Adam", lr=cfg["learning_rate"], schedule="constant 2 epochs, then x0.9 per epoch",
                           batch=cfg["batch_size"], loss="pinball, 9 quantiles" if cfg.get("quantiles") else "MSE",
                           windows_per_epoch=recs[0]["train_windows"], stride=cfg["train_stride"], steps=None,
                           stopping=f"best val loss, patience {cfg['patience']}, cap {cfg['epochs']} epochs",
                           best_epoch=(min(r["best_epoch"] for r in recs), max(r["best_epoch"] for r in recs)),
                           epochs_run=(min(r["epochs_run"] for r in recs), max(r["epochs_run"] for r in recs)))
            else:
                cfg = _yaml(Path(recs[0]["train_config"]))
                row.update(optimizer="AdamW (HF Trainer)", lr=cfg["learning_rate"], schedule=f"{cfg['lr_scheduler_type']} decay to 0",
                           batch=cfg["per_device_train_batch_size"], loss="cross-entropy over Chronos tokens",
                           windows_per_epoch=None, stride=None, steps=cfg["max_steps"],
                           stopping=f"fixed {cfg['max_steps']} steps, last checkpoint kept", best_epoch=None, epochs_run=None)
            out.append(row)
    return out


def _yaml(path: Path) -> dict:
    """The scalar `key: value` lines of a Chronos training config (no yaml dependency)."""
    out = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if ":" in line and not line.startswith("-"):
            k, v = (x.strip() for x in line.split(":", 1))
            if v:
                try:
                    out[k] = float(v) if any(ch in v for ch in ".e") else int(v)
                except ValueError:
                    out[k] = v
    return out


def _span(pair: tuple | None, fmt_: str = "{:.0f}") -> str:
    if pair is None:
        return "–"
    lo, hi = (fmt_.format(x) for x in pair)
    return lo if lo == hi else f"{lo}-{hi}"


def training_table(rows_: list[dict]) -> str:
    """Markdown: the training recipe and what each run actually did (kept epoch, epochs run, train seconds over the seeds)."""
    lines = ["| model | train data | optimizer | lr | schedule | batch | loss | windows per epoch (stride) | steps | stopping rule | kept epoch | epochs run | train s |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows_:
        windows = "–" if r["windows_per_epoch"] is None else f"{r['windows_per_epoch']:,} ({r['stride']})"
        steps = "–" if r["steps"] is None else str(r["steps"])
        lines.append(f"| {r['label']} | {r['pct']}% | {r['optimizer']} | {r['lr']:g} | {r['schedule']} | {r['batch']} | {r['loss']} | {windows} | {steps} "
                     f"| {r['stopping']} | {_span(r['best_epoch'])} | {_span(r['epochs_run'])} | {_span(r['train_seconds'])} |")
    return "\n".join(lines)


def report(rows_: list[dict], su_total: float, training_rows_: list[dict] | None = None) -> str:
    parts = ["# EX-03 tables: the grid at H = 6 / 36 / 64", "",
             "Generated by `python -m wpf.grid_report` from `results/ex_grid.json`, the seed summaries and the Chronos-T5-base records. "
             "Mean ± std over seeds 2021, 2022, 2023 where a model was run three times; single runs show the value alone. "
             "Validation picked every recipe; the test split was scored once per final model. "
             f"Grid cost: {su_total:.1f} SU for {sum(r['n_runs'] for r in rows_ if r['model'] in grid.MODELS)} runs.", ""]
    for period, title in (("val", "Validation"), ("test", "Test")):
        for metric, name in (("mase", "MASE"), ("wql", "WQL"), ("mae", "MAE (kW)")):
            parts += [f"## {title}: {name}", "", metric_table(rows_, period, metric), ""]
    parts += ["## Cost", "", "SU per run is the whole job (training plus scoring the validation and test windows); training SU is the "
              "training time alone at the allocation's billing weight (12 SU per V100-hour), the GPU-hours figure of RQ3.", "", cost_table(rows_), ""]
    if training_rows_ is not None:
        parts += ["## Training process", "", "How each trained model was fitted (EX-06). The from-scratch models see every window of their training "
                  "fraction once per epoch and keep the epoch with the lowest validation loss on the shared windows; kept epoch, epochs run and "
                  "train seconds are the range over seeds 2021, 2022, 2023. The Chronos fine-tunes run a fixed number of steps on sampled windows, "
                  "the paper's recipe at lr 1e-5 (the paper's 1e-3 damaged the pretrained model on this data, 5000 steps was worse than 1000, "
                  "see CF-01 and CF-06). Per-epoch curves: `docs/figures/ex03_training_curves.png` (`scripts/analysis/plot_training_curves.py`).",
                  "", training_table(training_rows_), ""]
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="docs/analysis/ex03_tables.md")
    ap.add_argument("--job", action="append", default=[], metavar="NAME=JOBID", help="Slurm job id of a base run whose record has none")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    rows_ = rows(a.results, dict(j.split("=", 1) for j in a.job))
    su_total = json.loads((Path(a.results) / "ex_grid.json").read_text())["su_total"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(report(rows_, su_total, training_rows(a.results)))
    _LOG.info("%d rows -> %s", len(rows_), a.out)


if __name__ == "__main__":
    main()
