"""Live demo: zero-shot Chronos on one turbine window, next to persistence, on a laptop CPU.

Takes one turbine and one of the shared test origins (DS-02), gives Chronos the 288 kW readings before it, the
same context `wpf.chronos_eval` builds, and draws the 64-step forecast (median and 10-90% band) over the truth,
with the persistence line the whole report compares against. Prints MAE and MASE of both at H = 6 / 36 / 64 on
that window, next to the farm-wide test numbers in `results/` so the audience sees one window against the table.

Technical decisions:
- Same window definition as the evaluation (`splits.eval_origins`, `LOOKBACK`, `HORIZONS`), same context mode
  `keep` and the same median-as-point rule as `wpf.chronos_eval`, so the demo forecast is one cell of the scored
  arrays, not a different pipeline.
- MASE on one window uses the turbine's own training-period seasonal-naive scale (`metrics.mase_scale`), the
  denominator the table uses; MAE is over the valid target readings only, as the metrics do.
- Chronos samples 20 paths, so two runs differ a little; `--seed` (default 0) fixes the draw for the demo.
- The model runs on CPU in fp32: chronos-t5-small needs about 2 s for one window on a laptop. The checkpoint
  must be in the Hugging Face cache or downloadable (about 190 MB on first use).

`--sweep N` then scores N evenly spaced test origins of the same turbine with a running Chronos-versus-persistence
tally, so the audience watches the one-window win average out to the farm-wide tie.

Usage:
    python scripts/demo/forecast_one.py --turbine 76 --origin-index 56 --sweep 30
    python scripts/demo/forecast_one.py --turbine 76 --origin-index 56 --out output/demo_forecast.png
    python scripts/demo/forecast_one.py --model amazon/chronos-t5-tiny   # faster, weaker
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from wpf import chronos_eval, metrics
from wpf.data import splits

_LOG = logging.getLogger(__name__)

REFERENCE = {"Chronos zero-shot": "results/ex_chronos_zeroshot_test.json",
             "persistence": "results/baseline_persistence_test.json"}


def window(patv: np.ndarray, valid: np.ndarray, split: splits.Split, turbine: int, origin_index: int,
           period: str = "test") -> dict[str, np.ndarray | int]:
    """Context, target and target mask of one (turbine row, shared origin) window, plus the origin step."""
    _LOG.debug("turbine=%d origin_index=%d period='%s'", turbine, origin_index, period)
    origins = splits.eval_origins(split, period)
    if not 0 <= origin_index < len(origins):
        raise ValueError(f"origin_index must be in [0, {len(origins)}) for {period}")
    origin = int(origins[origin_index])
    horizon = max(splits.HORIZONS)
    x, y = splits.windows_at(patv[turbine : turbine + 1], np.array([origin]), horizon)
    _, mask = splits.windows_at(valid[turbine : turbine + 1], np.array([origin]), horizon)
    return {"context": x[0, 0].astype(np.float32), "target": y[0, 0], "valid": mask[0, 0], "origin": origin}


def persistence(context: np.ndarray, horizon: int = max(splits.HORIZONS)) -> np.ndarray:
    """The last observed context reading, repeated: `metrics.persistence_forecast` for one window."""
    observed = context[~np.isnan(context)]
    last = float(observed[-1]) if len(observed) else 0.0
    return np.full(horizon, last)


def window_metrics(pred: np.ndarray, target: np.ndarray, valid: np.ndarray, scale: float) -> dict[str, dict[str, float]]:
    """MAE and MASE of one window's point forecast at each horizon, over the valid target readings."""
    _LOG.debug("pred.shape=%s scale=%s", pred.shape, scale)
    out = {}
    for h in splits.HORIZONS:
        m = valid[:h]
        mae = float(np.abs(pred[:h][m] - target[:h][m]).mean()) if m.any() else float("nan")
        out[str(h)] = {"mae": mae, "mase": mae / scale if np.isfinite(scale) and scale > 0 else float("nan"), "n_valid": int(m.sum())}
    return out


def sweep(pipeline, patv: np.ndarray, valid: np.ndarray, split: splits.Split, turbine: int, n: int, scale: float,
          period: str = "test", batch_size: int = 5) -> dict[str, float]:
    """Score `n` evenly spaced shared origins of one turbine, printing a running tally after every batch.

    Returns the mean MASE at the longest horizon for Chronos and persistence and the count of windows each wins.
    """
    _LOG.debug("turbine=%d n=%d period='%s'", turbine, n, period)
    origins = splits.eval_origins(split, period)
    picks = np.unique(np.linspace(0, len(origins) - 1, n).round().astype(int))
    horizon = max(splits.HORIZONS)
    x, y = splits.windows_at(patv[turbine : turbine + 1], origins[picks], horizon)
    _, m = splits.windows_at(valid[turbine : turbine + 1], origins[picks], horizon)
    x, y, m = x[0].astype(np.float32), y[0], m[0]
    chronos, pers, wins = [], [], [0, 0]
    print(f"\n{'windows':>8s}{'Chronos MASE':>14s}{'persist. MASE':>15s}{'Chronos wins':>14s}")
    for i in range(0, len(picks), batch_size):
        _, median = chronos_eval.forecast(pipeline, x[i : i + batch_size], horizon=horizon, batch_size=batch_size)
        for j, med in enumerate(median):
            k = i + j
            if not m[k].any():
                continue
            c = window_metrics(med.astype(np.float64), y[k], m[k], scale)[str(horizon)]["mase"]
            q = window_metrics(persistence(x[k], horizon), y[k], m[k], scale)[str(horizon)]["mase"]
            chronos.append(c)
            pers.append(q)
            wins[0 if c < q else 1] += 1
        print(f"{len(chronos):8d}{np.nanmean(chronos):14.3f}{np.nanmean(pers):15.3f}{wins[0]:8d} of {len(chronos)}", flush=True)
    return {"windows": len(chronos), "chronos_mase": float(np.nanmean(chronos)), "persistence_mase": float(np.nanmean(pers)),
            "chronos_wins": wins[0], "persistence_wins": wins[1]}


def reference_rows(root: Path = Path(".")) -> dict[str, dict[str, dict[str, float]]]:
    """Farm-wide test metrics from the committed result files, where present."""
    rows = {}
    for name, rel in REFERENCE.items():
        path = root / rel
        if path.exists():
            rows[name] = json.loads(path.read_text())
    return rows


def plot(w: dict, q: np.ndarray, pers: np.ndarray, turbine_id: int, out: Path, quantiles=chronos_eval.QUANTILES) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    L, H = len(w["context"]), len(w["target"])
    t_ctx, t_fut = np.arange(-L, 0) / 6.0, np.arange(H) / 6.0  # hours relative to the origin
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(t_ctx, w["context"], color="#555555", lw=1, label="history (288 steps, 48 h)")
    truth = np.where(w["valid"], w["target"], np.nan)
    ax.plot(t_fut, truth, color="black", lw=1.6, label="truth (valid readings)")
    lo, hi = q[quantiles.index(0.1)], q[quantiles.index(0.9)]
    ax.fill_between(t_fut, lo, hi, color="#2A7F9E", alpha=0.25, label="Chronos 10-90%")
    ax.plot(t_fut, q[quantiles.index(0.5)], color="#2A7F9E", lw=2, label="Chronos median (zero-shot)")
    ax.plot(t_fut, pers, color="#D08A00", lw=1.5, ls="--", label="persistence")
    ax.axvline(0, color="#999999", lw=0.8)
    for h in splits.HORIZONS:
        ax.axvline(h / 6.0, color="#cccccc", lw=0.6, ls=":")
    ax.set_xlim(-24, H / 6.0)
    ax.set_xlabel("hours from the forecast origin")
    ax.set_ylabel("active power, kW")
    ax.set_title(f"Turbine {turbine_id}, test origin at step {w['origin']} (day {w['origin'] // splits.SLOTS_PER_DAY + 1})")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-shot Chronos on one SDWPF turbine window, next to persistence.")
    ap.add_argument("--turbine", type=int, default=76, help="TurbID (1 to 134)")
    ap.add_argument("--origin-index", type=int, default=56, help="which shared test origin (0 to 194)")
    ap.add_argument("--period", default="test", choices=("val", "test"))
    ap.add_argument("--model", default="amazon/chronos-t5-small")
    ap.add_argument("--clean", default="data/sdwpf/clean.parquet")
    ap.add_argument("--splits", default="results/ds02_splits.json")
    ap.add_argument("--out", type=Path, default=Path("output/demo_forecast.png"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sweep", type=int, default=0, help="after the one window, score this many test origins of the turbine with a running tally")
    ap.add_argument("--seed", type=int, default=0, help="Chronos draws 20 sample paths; the seed makes the run repeatable")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    from wpf.data import sdwpf

    t0 = time.time()
    frame = sdwpf.load_clean(a.clean)
    patv, valid = sdwpf.to_dense(frame, "Patv").astype(np.float64), sdwpf.to_dense(frame, "valid").astype(bool)
    ids = np.sort(frame["TurbID"].unique())
    row = int(np.searchsorted(ids, a.turbine))
    if row >= len(ids) or ids[row] != a.turbine:
        raise SystemExit(f"turbine {a.turbine} not in the data")
    split = splits.load_splits(a.splits)
    print(f"data: {patv.shape[0]} turbines x {patv.shape[1]} steps, loaded in {time.time() - t0:.1f} s")

    w = window(patv, valid, split, row, a.origin_index, a.period)
    print(f"window: turbine {a.turbine}, {a.period} origin {w['origin']} (day {w['origin'] // splits.SLOTS_PER_DAY + 1}), "
          f"{int(np.isnan(w['context']).sum())} missing of 288 history steps, {int(w['valid'].sum())} of 64 target steps valid")

    t1 = time.time()
    pipeline = chronos_eval.load_pipeline(a.model, a.device)
    print(f"model: {a.model}, {chronos_eval.num_parameters(pipeline)['total'] / 1e6:.1f}M parameters, loaded in {time.time() - t1:.1f} s")
    t2 = time.time()
    q, median = chronos_eval.forecast(pipeline, w["context"][None, :])
    q, median = q[:, 0], median[0]
    print(f"forecast: 64 steps, 9 quantiles in {time.time() - t2:.2f} s on {a.device}")

    start, end = splits.mase_train_range(split)
    scale = float(metrics.mase_scale(patv[row : row + 1, start:end], valid[row : row + 1, start:end])[0])
    pers = persistence(w["context"])
    scores = {"Chronos zero-shot": window_metrics(median.astype(np.float64), w["target"], w["valid"], scale),
              "persistence": window_metrics(pers, w["target"], w["valid"], scale)}
    ref = reference_rows()
    print(f"\n{'':20s}" + "".join(f"{'H=' + str(h):>22s}" for h in splits.HORIZONS))
    print(f"{'this window':20s}" + "".join(f"{'MAE kW / MASE':>22s}" for _ in splits.HORIZONS))
    for name, s in scores.items():
        print(f"{name:20s}" + "".join(f"{s[str(h)]['mae']:13.0f} / {s[str(h)]['mase']:6.3f}" for h in splits.HORIZONS))
    if ref:
        print(f"{'farm-wide test':20s}{'(results/, all turbines and origins)':>44s}")
        for name, r in ref.items():
            print(f"{name:20s}" + "".join(f"{r[str(h)]['mae']:13.0f} / {r[str(h)]['mase']:6.3f}" for h in splits.HORIZONS))

    plot(w, q, pers, a.turbine, a.out)
    print(f"\nfigure -> {a.out}")
    if a.sweep:
        print(f"\nsweep: {a.sweep} {a.period} origins of turbine {a.turbine}, H = {max(splits.HORIZONS)}, running mean MASE")
        t3 = time.time()
        r = sweep(pipeline, patv, valid, split, row, a.sweep, scale, a.period)
        print(f"{r['windows']} windows in {time.time() - t3:.0f} s: Chronos {r['chronos_mase']:.3f}, persistence {r['persistence_mase']:.3f}; "
              f"Chronos wins {r['chronos_wins']}, persistence wins {r['persistence_wins']}")


if __name__ == "__main__":
    main()
