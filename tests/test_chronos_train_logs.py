"""EX-06: the exported Chronos training logs are complete and say what the figure says."""
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_every_grid_cell_has_its_training_log():
    runs = json.loads((RESULTS / "ex06_chronos_train_loss.json").read_text())["runs"]
    for model in ("ft", "lora"):
        for pct in (5, 25, 100):
            for seed in (2021, 2022, 2023):
                r = runs[f"ex_chronos_{model}_{pct}pct_s{seed}"]
                assert r["step"] == list(range(50, 1001, 50)) and len(r["loss"]) == 20 and len(r["lr"]) == 20
    # the three seeds of a full fine-tune cell logged the same loss: the seed flag changes the inference sampling only
    s = [runs[f"ex_chronos_ft_5pct_s{seed}"]["loss"] for seed in (2021, 2022, 2023)]
    assert s[0] == s[1] == s[2]
    # the recipe check: lr 1e-3 lowers the loss far more than lr 1e-5, and the random-init control never reaches the pretrained start
    assert runs["chronos_ft_5pct_nan"]["loss"][-1] < runs["chronos_ft_5pct_lr1e-5_nan"]["loss"][-1] - 0.3
    assert min(runs["chronos_scratch_5pct_lr1e-3_nan"]["loss"]) > max(runs["chronos_ft_5pct_lr1e-5_nan"]["loss"])
