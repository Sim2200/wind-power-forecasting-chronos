"""The EX-03 report reads the grid table and seed summaries into one row per (model, fraction) and formats the tables."""
import json
from pathlib import Path

from wpf import grid, grid_report

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_rows_cover_the_grid_and_the_baselines():
    rows = grid_report.rows(RESULTS)
    keys = [(r["model"], r["pct"]) for r in rows]
    for model, spec in grid.MODELS.items():
        for pct in (grid.FRACTIONS if spec.seeded else (None,)):
            assert (model, pct) in keys
    assert ("persistence", None) in keys and ("seasonal_naive", None) in keys
    seeded = next(r for r in rows if r["model"] == "patchtst" and r["pct"] == 100)
    assert seeded["n_runs"] == 3 and seeded["val"]["64"]["mase"]["n"] == 3 and seeded["su"] > 0
    zero = next(r for r in rows if r["model"] == "chronos_zeroshot")
    assert zero["n_runs"] == 1 and zero["train_seconds"] is None and zero["val"]["6"]["mase"]["std"] is None
    point = next(r for r in rows if r["model"] == "patchtst_point" and r["pct"] == 5)
    assert "wql" not in point["val"]["6"]
    for key in (("chronos_base_ft", 100), ("chronos_ft_200", 5), ("chronos_ft_500", 5)):  # CF-06 rows, three seeds since EX-05
        assert key in keys
    base100 = next(r for r in rows if r["model"] == "chronos_base_ft" and r["pct"] == 100)
    assert base100["gpus"] == 2 and base100["n_runs"] == 3 and base100["test"]["64"]["mase"]["n"] == 3
    step200 = next(r for r in rows if r["model"] == "chronos_ft_200")
    assert step200["gpus"] == 1 and step200["n_runs"] == 3 and step200["val"]["64"]["mase"]["std"] is not None
    base5 = next(r for r in rows if r["model"] == "chronos_base_ft" and r["pct"] == 5)
    assert base5["n_runs"] == 1 and base5["val"]["64"]["mase"]["std"] is None


def test_fmt_and_tables():
    assert grid_report.fmt({"mean": 0.5934, "std": 0.0011, "n": 3}) == "0.593 ± 0.001"
    assert grid_report.fmt({"mean": 0.5934, "std": None, "n": 1}) == "0.593"
    assert grid_report.fmt(None) == "–" and grid_report.fmt({"mean": None, "std": None, "n": 1}) == "–"
    rows = [{"model": "lstm", "label": "LSTM", "pct": 25, "n_runs": 3, "su": 0.76, "gpus": 1, "trainable_parameters": 1_000_000,
             "train_seconds": 100.0, "inference_seconds": 1.0,
             "val": {h: {"mase": {"mean": 0.5, "std": 0.01, "n": 3}} for h in grid.HORIZONS},
             "test": {h: {"mase": {"mean": 0.4, "std": 0.01, "n": 3}} for h in grid.HORIZONS}}]
    table = grid_report.metric_table(rows, "val", "mase")
    assert "| LSTM | 25% | 0.500 ± 0.010 | 0.500 ± 0.010 | 0.500 ± 0.010 |" in table
    assert grid_report.metric_table(rows, "val", "wql").count("–") == 3
    cost = grid_report.cost_table(rows)
    assert "| LSTM | 25% | 3 | 0.76 | – | 1 | 1.00M | 100 | 1 | 0.500 ± 0.010 | 0.400 ± 0.010 |" in cost


def test_report_has_every_section(tmp_path):
    rows = grid_report.rows(RESULTS)
    text = grid_report.report(rows, 107.8)
    for section in ("## Validation: MASE", "## Validation: WQL", "## Test: MASE", "## Test: MAE (kW)", "## Cost"):
        assert section in text
    assert "107.8 SU for 46 runs" in text
    per_horizon = next(r for r in rows if r["model"] == "patchtst_per_horizon")
    assert set(per_horizon["val"]) == {"6", "36"} and per_horizon["train_su"] is None and per_horizon["n_runs"] == 3
    assert next(r for r in rows if r["model"] == "patchtst_shared_lr1e-4")["val"]["64"]["mase"]["n"] == 3
    assert next(r for r in rows if r["model"] == "patchtst" and r["pct"] == 100)["train_su"] > 0


def test_training_rows_and_table():
    rows = grid_report.training_rows(RESULTS)
    assert [(r["model"], r["pct"]) for r in rows] == [(m, p) for m in grid_report.FROM_SCRATCH + grid_report.CHRONOS_TRAINED for p in grid.FRACTIONS]
    pt = next(r for r in rows if r["model"] == "patchtst" and r["pct"] == 100)
    assert pt["n_runs"] == 3 and pt["lr"] == 3e-5 and pt["windows_per_epoch"] == 529_491 and pt["stride"] == 6
    assert pt["best_epoch"] == (1, 1) and pt["epochs_run"] == (6, 6) and pt["steps"] is None
    ft = next(r for r in rows if r["model"] == "chronos_ft" and r["pct"] == 5)
    assert ft["steps"] == 1000 and ft["lr"] == 1e-5 and ft["batch"] == 32 and ft["best_epoch"] is None
    table = grid_report.training_table(rows)
    assert "| PatchTST (quantile) | 100% | Adam | 3e-05 | constant 2 epochs, then x0.9 per epoch | 128 | pinball, 9 quantiles | 529,491 (6) | – | best val loss, patience 5, cap 30 epochs | 1 | 6 |" in table
    assert "| Chronos-small, full fine-tune | 5% | AdamW (HF Trainer) | 1e-05 | linear decay to 0 | 32 |" in table
    assert "## Training process" in grid_report.report(grid_report.rows(RESULTS), 107.8, rows)
