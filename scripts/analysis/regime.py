"""EX-05: does the week's weather decide who wins? Per week of each held-out period (grid test days 196 to 245, fold 2 test
days 171 to 196, fold 3 test days 146 to 171): the MASE of PatchTST, the LSTM, zero-shot Chronos and persistence (mean over
the seeds that ran), next to the week's wind regime from the data itself: farm-mean wind speed, its spread, the farm's
ramp rate (mean absolute change of farm-mean power per 10-minute step, kW), and the share of valid readings. The same
statistics over each fold's training days say what "a week like training" means. Pearson and Spearman correlations of the
from-scratch minus zero-shot MASE difference with the ramp rate, pooled over the weeks of the three periods, are the test
of "PatchTST wins when the week looks like training".

    python scripts/analysis/regime.py [--output output] [--out results/ex05_regime.json]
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
import test_breakdown  # noqa: E402
from wpf import metrics  # noqa: E402
from wpf.data import sdwpf, splits  # noqa: E402

_LOG = logging.getLogger(__name__)
WEEK = test_breakdown.WEEK
HORIZONS = ("36", "64")
# {period: (split file, period in the split, {model: [(record stem, array in _pred.npz)]})}
PERIODS = {
    "grid_test": ("results/ds02_splits.json", "test", {
        "patchtst_100": [(f"ex_patchtst_100pct_s{s}", "test") for s in (2021, 2022, 2023)],
        "lstm_100": [(f"ex_lstm_100pct_s{s}", "test") for s in (2021, 2022, 2023)],
        "chronos_zeroshot": [("ex_chronos_zeroshot", "test")]}),
    "fold2_test": ("results/ds02_splits_fold2.json", "test", {
        "patchtst_100": [("fold2_patchtst_100pct", "test"), ("fold2_patchtst_100pct_s2022", "test"), ("fold2_patchtst_100pct_s2023", "test")],
        "lstm_100": [("fold2_lstm_100pct", "test"), ("fold2_lstm_100pct_s2022", "test"), ("fold2_lstm_100pct_s2023", "test")],
        "chronos_zeroshot": [("ex_chronos_zeroshot", "val")]}),  # the grid's val origins are fold 2's test origins
    "fold3_test": ("results/ds02_splits_fold3.json", "test", {
        "patchtst_100": [(f"fold3_patchtst_100pct_s{s}", "test") for s in (2021, 2022, 2023)],
        "lstm_100": [(f"fold3_lstm_100pct_s{s}", "test") for s in (2021, 2022, 2023)],
        "chronos_zeroshot": [("fold3_chronos_zeroshot", "test")]}),
}
DAY_LABEL = {"grid_test": "days 196 to 245", "fold2_test": "days 171 to 196", "fold3_test": "days 146 to 171"}


def regime(patv: np.ndarray, wspd: np.ndarray, valid: np.ndarray, lo: int, hi: int) -> dict:
    """Weather statistics of the slots [lo, hi): farm means over the turbines with a valid reading at each slot."""
    p, w, v = patv[:, lo:hi], wspd[:, lo:hi], valid[:, lo:hi]
    n = v.sum(axis=0)
    farm_power = np.where(n > 0, np.where(v, p, 0.0).sum(axis=0) / np.maximum(n, 1), np.nan)
    farm_wspd = np.where(n > 0, np.where(v, np.nan_to_num(w), 0.0).sum(axis=0) / np.maximum(n, 1), np.nan)
    return {"wspd_mean": round(float(np.nanmean(farm_wspd)), 3), "wspd_std": round(float(np.nanstd(farm_wspd)), 3),
            "power_mean_kw": round(float(np.nanmean(farm_power)), 1),
            "ramp_kw": round(float(np.nanmean(np.abs(np.diff(farm_power)))), 2),
            "valid_share": round(float(v.mean()), 4), "slots": int(hi - lo)}


def weeks_of(period: str, output: Path, patv: np.ndarray, wspd: np.ndarray, valid: np.ndarray) -> dict:
    split_file, which, models = PERIODS[period]
    split = splits.load_splits(split_file)
    origins = splits.eval_origins(split, which)
    y, v, scale = metrics.eval_inputs(patv, valid, split, which)
    preds = {}
    for key, runs in models.items():
        arrays = []
        for stem, array in runs:
            path = output / f"{stem}_pred.npz"
            if not path.exists():
                _LOG.warning("missing %s", path)
                continue
            with np.load(path) as f:
                arrays.append(f[array].astype(np.float64))
        if arrays:
            preds[key] = arrays
    preds["persistence"] = [metrics.persistence_forecast(patv, origins)]
    mase = test_breakdown.weekly(preds, y, v, scale, origins)
    week = (origins - origins[0]) // WEEK
    weather = []
    for w in range(int(week.max()) + 1):
        o = origins[week == w]
        weather.append(regime(patv, wspd, valid, int(o.min()), int(o.max()) + max(splits.HORIZONS)))
    train = regime(patv, wspd, valid, split.train[0], split.train[1])
    return {"days": DAY_LABEL[period], "n_weeks": len(weather), "seeds": {k: len(r) for k, r in preds.items()},
            "mase": mase, "weather": weather, "train": train}


def _average_ranks(a: np.ndarray) -> np.ndarray:
    """Ranks with ties given their mean rank, as Spearman's rho needs."""
    order = np.argsort(a, kind="stable")
    ranks = np.empty(len(a), dtype=float)
    ranks[order] = np.arange(len(a), dtype=float)
    for value in np.unique(a):
        same = a == value
        ranks[same] = ranks[same].mean()
    return ranks


def correlations(result: dict) -> dict:
    out = {}
    for model in ("patchtst_100", "lstm_100"):
        out[model] = {}
        for h in HORIZONS:
            diff, ramp, wspd = [], [], []
            for period, rec in result["periods"].items():
                for w, weather in enumerate(rec["weather"]):
                    diff.append(rec["mase"][model][h][w] - rec["mase"]["chronos_zeroshot"][h][w])
                    ramp.append(weather["ramp_kw"])
                    wspd.append(weather["wspd_mean"])
            diff, ramp, wspd = map(np.asarray, (diff, ramp, wspd))
            rank = _average_ranks
            out[model][h] = {"n_weeks": len(diff),
                             "pearson_ramp": round(float(np.corrcoef(diff, ramp)[0, 1]), 3),
                             "spearman_ramp": round(float(np.corrcoef(rank(diff), rank(ramp))[0, 1]), 3),
                             "pearson_wspd": round(float(np.corrcoef(diff, wspd)[0, 1]), 3),
                             "spearman_wspd": round(float(np.corrcoef(rank(diff), rank(wspd))[0, 1]), 3),
                             "weeks_from_scratch_wins": int((diff < 0).sum())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--output", default="output")
    ap.add_argument("--clean", default="data/sdwpf/clean.parquet")
    ap.add_argument("--out", default="results/ex05_regime.json")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    frame = sdwpf.load_clean(a.clean)
    patv = sdwpf.to_dense(frame, "Patv").astype(np.float64)
    wspd = sdwpf.to_dense(frame, "Wspd").astype(np.float64)
    valid = sdwpf.to_dense(frame, "valid").astype(bool)
    result = {"week_days": 7, "periods": {p: weeks_of(p, Path(a.output), patv, wspd, valid) for p in PERIODS}}
    result["correlations"] = correlations(result)
    Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    for p, rec in result["periods"].items():
        _LOG.info("%s train ramp %.1f kW, wspd %.2f", p, rec["train"]["ramp_kw"], rec["train"]["wspd_mean"])
        for w, weather in enumerate(rec["weather"]):
            _LOG.info("  week %d ramp %6.1f wspd %5.2f  H=64 patchtst %.3f lstm %.3f zeroshot %.3f persistence %.3f", w + 1, weather["ramp_kw"],
                      weather["wspd_mean"], rec["mase"]["patchtst_100"]["64"][w], rec["mase"]["lstm_100"]["64"][w],
                      rec["mase"]["chronos_zeroshot"]["64"][w], rec["mase"]["persistence"]["64"][w])
    _LOG.info("correlations %s", json.dumps(result["correlations"]))


if __name__ == "__main__":
    main()
