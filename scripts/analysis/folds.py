"""EX-03 / EX-04 extra folds: the split moved back by 25-day steps, so earlier months become held-out test periods.

Fold 2 is `splits.make_split((146, 25, 25))`: train on the first 146 days, validate on the next 25, test on days 171 to 196, which
are exactly the DS-02 validation months (same forecast origins). Fold 3 is `(121, 25, 25)`: test on days 146 to 171. PatchTST and
the LSTM are retrained on each fold (`configs/{sdwpf_100pct_lr3e-5,lstm_100pct_s2021}_fold<N>.json`, early stopping on the fold's
own validation days), so their score on the fold's test days is a test score, not the grid's selection-biased validation score.

The Chronos forecasts on fold 2 need no retraining: nothing of theirs was selected on days 171 to 196, so their grid `val`
predictions are rescored as the fold's test (`score-chronos`; the MASE scale is the fold's train range, so the numbers differ
slightly from the grid's val column). On fold 3 only zero-shot Chronos is valid, scored by `wpf.chronos_eval --splits`: the
fine-tuned models saw days 146 to 171 in training. Persistence is built from the data (`score-persistence`), and `bootstrap`
gives every fold-test score a 95% interval from resampled origins, paired to zero-shot, like `test_breakdown.py` does for the grid.

    python scripts/analysis/folds.py write-split --fold 3                  -> results/ds02_splits_fold3.json
    python scripts/analysis/folds.py score-chronos [--output output]       -> results/fold2_chronos_<name>_test.json (fold 2 only)
    python scripts/analysis/folds.py score-persistence --fold N            -> results/fold<N>_persistence_test.json
    python scripts/analysis/folds.py bootstrap --fold N [--output output]  -> results/fold<N>_bootstrap.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wpf import metrics, score_sdwpf  # noqa: E402
from wpf.data import splits  # noqa: E402

_LOG = logging.getLogger(__name__)
FOLDS = {2: (146, 25, 25), 3: (121, 25, 25)}
# fold 2: grid records whose `val` predictions are the fold's test forecasts
CHRONOS = {"zeroshot": "ex_chronos_zeroshot", "ft_100pct": "ex_chronos_ft_100pct_s2021", "lora_100pct": "ex_chronos_lora_100pct_s2021",
           "base_ft_100pct": "chronos_ft_base_100pct_nan_g2"}
# bootstrap: {fold: {model key: (record name, array in its _pred.npz)}}; persistence is added from the data
SOURCES = {
    2: {"patchtst_100": ("fold2_patchtst_100pct", "test"), "lstm_100": ("fold2_lstm_100pct", "test"),
        "chronos_ft_100": ("ex_chronos_ft_100pct_s2021", "val"), "chronos_lora_100": ("ex_chronos_lora_100pct_s2021", "val"),
        "chronos_base_ft_100": ("chronos_ft_base_100pct_nan_g2", "val"), "chronos_zeroshot": ("ex_chronos_zeroshot", "val")},
    3: {"patchtst_100": ("fold3_patchtst_100pct_s2021", "test"), "lstm_100": ("fold3_lstm_100pct_s2021", "test"),
        "chronos_zeroshot": ("fold3_chronos_zeroshot", "test")},
}


def fold_split(fold: int) -> splits.Split:
    return splits.make_split(FOLDS[fold])


def split_path(fold: int, results: str | Path = "results") -> Path:
    return Path(results) / f"ds02_splits_fold{fold}.json"


def fold2_split() -> splits.Split:  # kept for the fold-2 callers
    return fold_split(2)


def _data(clean: str) -> tuple[np.ndarray, np.ndarray]:
    from wpf.data import sdwpf

    frame = sdwpf.load_clean(clean)
    return sdwpf.to_dense(frame, "Patv").astype(np.float64), sdwpf.to_dense(frame, "valid").astype(bool)


def score_chronos(output: Path, results: Path, patv: np.ndarray, valid: np.ndarray) -> None:
    split = fold_split(2)
    grid_split = splits.load_splits(results / "ds02_splits.json")
    assert np.array_equal(splits.eval_origins(grid_split, "val"), splits.eval_origins(split, "test"))
    for name, cell in CHRONOS.items():
        path = output / f"{cell}_pred.npz"
        if not path.exists():
            _LOG.warning("missing %s", path)
            continue
        with np.load(path) as f:
            res = score_sdwpf.score(patv, valid, split, f["val"].astype(np.float64), "test", quantile_pred=f["val_q"].astype(np.float64),
                                    quantiles=tuple(float(q) for q in f["quantiles"]))
        out = results / f"fold2_chronos_{name}_test.json"
        metrics.save_results(out, res)
        _LOG.info("%s mase %s", out, {h: round(r["mase"], 3) for h, r in res.items()})


def score_persistence(fold: int, results: Path, patv: np.ndarray, valid: np.ndarray) -> None:
    split = fold_split(fold)
    pred = metrics.persistence_forecast(patv, splits.eval_origins(split, "test"))
    res = score_sdwpf.score(patv, valid, split, pred, "test")
    out = results / f"fold{fold}_persistence_test.json"
    metrics.save_results(out, res)
    _LOG.info("%s mase %s", out, {h: round(r["mase"], 3) for h, r in res.items()})


def bootstrap_fold(fold: int, output: Path, results: Path, patv: np.ndarray, valid: np.ndarray) -> dict:
    import test_breakdown

    split = fold_split(fold)
    y, v, scale = metrics.eval_inputs(patv, valid, split, "test")
    preds = {}
    for key, (name, array) in SOURCES[fold].items():
        path = output / f"{name}_pred.npz"
        if not path.exists():
            _LOG.warning("missing %s", path)
            continue
        with np.load(path) as f:
            preds[key] = [f[array].astype(np.float64)]
    preds["persistence"] = [metrics.persistence_forecast(patv, splits.eval_origins(split, "test"))]
    result = {"fold": fold, "days": FOLDS[fold], "test": test_breakdown.bootstrap(preds, y, v, scale, models=tuple(preds)),
              "bootstrap_resamples": 1000, "seed_runs": "seed 2021 of each model"}
    out = results / f"fold{fold}_bootstrap.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    for key, row in result["test"].items():
        _LOG.info("fold %d %-20s H=64 %.3f [%.3f, %.3f] diff vs zero-shot %s", fold, key, row["64"]["mase"], *row["64"]["ci"], row["64"].get("diff_ci"))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("write-split", "score-chronos", "score-persistence", "bootstrap"))
    ap.add_argument("--fold", type=int, default=2, choices=sorted(FOLDS))
    ap.add_argument("--output", default="output")
    ap.add_argument("--clean", default="data/sdwpf/clean.parquet")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    results = Path(a.results)
    if a.command == "write-split":
        splits.save_splits(split_path(a.fold, results), fold_split(a.fold))
        _LOG.info("-> %s: %s", split_path(a.fold, results), splits.to_dict(fold_split(a.fold))["split"])
        return
    patv, valid = _data(a.clean)
    if a.command == "score-chronos":
        score_chronos(Path(a.output), results, patv, valid)
    elif a.command == "score-persistence":
        score_persistence(a.fold, results, patv, valid)
    else:
        bootstrap_fold(a.fold, Path(a.output), results, patv, valid)


if __name__ == "__main__":
    main()
