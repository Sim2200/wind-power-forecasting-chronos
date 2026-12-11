import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "demo"))
import forecast_one  # noqa: E402

from wpf.data import splits


@pytest.fixture
def data():
    split = splits.make_split((6, 1, 2))
    rng = np.random.default_rng(5)
    t = np.arange(split.n_steps)
    patv = 500 + 400 * np.sin(2 * np.pi * t / 144)[None, :] + rng.normal(0, 20, (3, split.n_steps))
    valid = rng.random(patv.shape) > 0.2
    patv[rng.random(patv.shape) < 0.03] = np.nan
    valid &= ~np.isnan(patv)
    return patv, valid, split


def test_window_is_one_cell_of_the_shared_evaluation_windows(data):
    patv, valid, split = data
    origins = splits.eval_origins(split, "test")
    w = forecast_one.window(patv, valid, split, 2, 3)
    assert w["origin"] == origins[3]
    assert w["context"].shape == (splits.LOOKBACK,) and w["context"].dtype == np.float32
    np.testing.assert_allclose(w["context"], patv[2, origins[3] - splits.LOOKBACK : origins[3]].astype(np.float32))
    np.testing.assert_array_equal(w["target"], patv[2, origins[3] : origins[3] + 64])
    np.testing.assert_array_equal(w["valid"], valid[2, origins[3] : origins[3] + 64])
    with pytest.raises(ValueError, match="origin_index"):
        forecast_one.window(patv, valid, split, 0, len(origins))


def test_persistence_repeats_the_last_observed_reading():
    ctx = np.array([1.0, 2.0, 3.0, np.nan], dtype=np.float32)
    np.testing.assert_array_equal(forecast_one.persistence(ctx, 4), [3.0, 3.0, 3.0, 3.0])
    np.testing.assert_array_equal(forecast_one.persistence(np.full(3, np.nan, dtype=np.float32), 2), [0.0, 0.0])


def test_window_metrics_use_valid_steps_and_the_scale():
    target = np.arange(64, dtype=float)
    valid = np.ones(64, dtype=bool)
    valid[:3] = False
    pred = target + 10.0
    m = forecast_one.window_metrics(pred, target, valid, scale=5.0)
    assert m["6"] == {"mae": 10.0, "mase": 2.0, "n_valid": 3}
    assert m["64"]["n_valid"] == 61 and m["64"]["mase"] == 2.0
    assert np.isnan(forecast_one.window_metrics(pred, target, np.zeros(64, bool), 5.0)["6"]["mae"])
    assert np.isnan(forecast_one.window_metrics(pred, target, valid, np.nan)["6"]["mase"])


class FlatPipeline:
    """Every quantile of every step = the last non-NaN context value: a persistence forecast with a band of width 0."""

    def predict_quantiles(self, inputs, prediction_length, quantile_levels, num_samples=None):
        import torch

        last = torch.stack([row[~torch.isnan(row)][-1] for row in inputs])
        q = last[:, None, None].expand(-1, prediction_length, len(quantile_levels))
        return q, q.mean(-1)


def test_sweep_counts_windows_and_ties_with_persistence(data, capsys):
    pytest.importorskip("torch")
    patv, valid, split = data
    r = forecast_one.sweep(FlatPipeline(), patv, valid, split, 1, 7, scale=50.0, batch_size=3)
    assert r["windows"] == 7 and r["chronos_wins"] + r["persistence_wins"] == 7
    assert r["chronos_mase"] == pytest.approx(r["persistence_mase"])  # same forecast, same score
    assert capsys.readouterr().out.count("\n") >= 1 + 3  # header + one tally line per batch
