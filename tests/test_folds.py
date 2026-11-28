"""The extra folds (EX-03 / EX-04): fold 2's test origins are the grid's validation origins, fold 3's test range is fold 2's
validation range, and the fold configs differ from the grid configs only in the split file."""
import json
import sys
from pathlib import Path

from wpf.data import splits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import folds  # noqa: E402


def test_fold2_test_origins_are_the_grid_val_origins():
    grid = splits.load_splits(ROOT / "results" / "ds02_splits.json")
    fold = splits.load_splits(ROOT / "results" / "ds02_splits_fold2.json")
    assert fold == folds.fold_split(2) == folds.fold2_split()
    assert fold.test == grid.val and fold.val[1] == grid.train[1]
    assert list(splits.eval_origins(fold, "test")) == list(splits.eval_origins(grid, "val"))


def test_fold3_tests_fold2s_validation_days():
    fold2 = splits.load_splits(ROOT / "results" / "ds02_splits_fold2.json")
    fold3 = splits.load_splits(ROOT / "results" / "ds02_splits_fold3.json")
    assert fold3 == folds.fold_split(3)
    assert fold3.test == fold2.val and fold3.n_steps == fold2.n_steps - 25 * splits.SLOTS_PER_DAY


def test_fold_configs_only_change_the_split():
    for fold in folds.FOLDS:
        for base in ("sdwpf_100pct_lr3e-5", "lstm_100pct_s2021"):
            a = json.loads((ROOT / "configs" / f"{base}.json").read_text())
            b = json.loads((ROOT / "configs" / f"{base}_fold{fold}.json").read_text())
            assert b.pop("splits_path") == f"results/ds02_splits_fold{fold}.json" and a == b


def test_bootstrap_sources_name_the_fold_records():
    for fold, sources in folds.SOURCES.items():
        assert "chronos_zeroshot" in sources and "patchtst_100" in sources
        for key, (name, array) in sources.items():
            assert array in ("val", "test")
            assert (array == "test") == name.startswith(f"fold{fold}_"), (fold, key)  # fold records hold test, grid records val
