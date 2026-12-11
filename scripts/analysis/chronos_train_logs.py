"""EX-06: the Chronos fine-tuning runs' training logs, pulled off Zaratan and kept in one JSON.

Chronos' scripts/training/train.py (Hugging Face Trainer) writes TensorBoard events under output/chronos/<run>/run-N/runs/:
training loss (token cross-entropy), learning rate and gradient norm every `log_steps` (50) optimizer steps; it has no
validation loop, so there is no per-step validation loss (the fine-tuned checkpoint is scored once on the shared
windows by wpf.chronos_eval). Compute nodes keep the events but the checkpoints were cleaned, so this script exports
the scalars of every run to results/ex06_chronos_train_loss.json, which plot_chronos_training.py reads anywhere.

    rsync -a --include='*/' --include='events.out.tfevents.*' --exclude='*' \
        zaratan:~/scratch.msml612/wind-power-forecasting-chronos/output/chronos/ ~/Downloads/chronos_trainer_states/
    python scripts/analysis/chronos_train_logs.py --logs ~/Downloads/chronos_trainer_states [--out results/ex06_chronos_train_loss.json]

A run with several run-N directories (a resubmission) keeps the last one, the one whose checkpoint was scored.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

TAGS = {"loss": "train/loss", "lr": "train/learning_rate", "grad_norm": "train/grad_norm"}


def read_events(path: Path) -> dict:
    """The logged scalars of one event file as {"step": [...], "loss": [...], "lr": [...], "grad_norm": [...]}."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(path), size_guidance={"scalars": 0})
    ea.Reload()
    tags = set(ea.Tags()["scalars"])
    out = {}
    for key, tag in TAGS.items():
        if tag in tags:
            events = ea.Scalars(tag)
            out.setdefault("step", [e.step for e in events])
            out[key] = [float(e.value) for e in events]
    return out


def export(logs: Path) -> dict:
    """{run name: scalars} for every output/chronos/<run>/run-N/runs/*/events.* under `logs`, last run-N per name."""
    runs: dict[str, tuple[int, Path]] = {}
    for f in sorted(logs.glob("*/run-*/runs/*/events.out.tfevents.*")):
        name = f.parents[3].name
        n = int(re.search(r"run-(\d+)", f.parents[2].name).group(1))
        if name not in runs or n > runs[name][0]:
            runs[name] = (n, f)
    out = {}
    for name, (n, f) in sorted(runs.items()):
        scalars = read_events(f)
        if scalars.get("loss"):
            out[name] = {"run": n, "host_dir": f.parent.name, **scalars}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logs", type=Path, required=True, help="local copy of output/chronos/ (event files only is enough)")
    ap.add_argument("--out", type=Path, default=Path("results/ex06_chronos_train_loss.json"))
    a = ap.parse_args()
    runs = export(a.logs)
    a.out.write_text(json.dumps({"log_steps": 50, "loss": "token cross-entropy, mean over the logging interval", "runs": runs}, indent=1))
    for name, r in runs.items():
        print(f"{name:44s} run-{r['run']} {len(r['step']):4d} points  loss {r['loss'][0]:.3f} -> {r['loss'][-1]:.3f}")
    print(f"{len(runs)} runs -> {a.out}")


if __name__ == "__main__":
    main()
