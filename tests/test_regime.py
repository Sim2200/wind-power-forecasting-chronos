"""EX-05 regime analysis: the period table names records that exist for every period, the correlations are computed over
every week of every period, and the committed result has the three periods with their training ramp rates."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import regime  # noqa: E402


def test_every_period_has_the_three_models_and_a_split_file():
    for period, (split_file, which, models) in regime.PERIODS.items():
        assert (ROOT / split_file).exists(), period
        assert which == "test" and set(models) == {"patchtst_100", "lstm_100", "chronos_zeroshot"}
        assert all(array in ("val", "test") for runs in models.values() for _, array in runs)


def test_fold2_zeroshot_reuses_the_grid_validation_forecasts():
    assert regime.PERIODS["fold2_test"][2]["chronos_zeroshot"] == [("ex_chronos_zeroshot", "val")]


def test_correlations_pool_every_week_and_count_wins():
    weeks = {"patchtst_100": {"36": [0.5, 0.4, 0.3], "64": [0.6, 0.5, 0.4]}, "lstm_100": {"36": [0.5, 0.5, 0.5], "64": [0.7, 0.4, 0.3]},
             "chronos_zeroshot": {"36": [0.4, 0.4, 0.4], "64": [0.5, 0.5, 0.5]}}
    weather = [{"ramp_kw": 10.0, "wspd_mean": 3.0}, {"ramp_kw": 20.0, "wspd_mean": 4.0}, {"ramp_kw": 30.0, "wspd_mean": 5.0}]
    out = regime.correlations({"periods": {"a": {"mase": weeks, "weather": weather}, "b": {"mase": weeks, "weather": weather}}})
    assert out["patchtst_100"]["64"]["n_weeks"] == 6 and out["patchtst_100"]["64"]["weeks_from_scratch_wins"] == 2
    assert out["patchtst_100"]["64"]["pearson_ramp"] == -1.0 and out["patchtst_100"]["64"]["spearman_ramp"] < -0.9 and out["lstm_100"]["36"]["weeks_from_scratch_wins"] == 0


def test_committed_result_covers_three_periods():
    result = json.loads((ROOT / "results" / "ex05_regime.json").read_text())
    assert set(result["periods"]) == set(regime.PERIODS)
    for rec in result["periods"].values():
        assert rec["n_weeks"] == len(rec["weather"]) == len(rec["mase"]["chronos_zeroshot"]["64"])
        assert rec["train"]["ramp_kw"] > max(w["ramp_kw"] for w in rec["weather"]) * 0.9
