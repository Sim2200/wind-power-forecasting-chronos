# Do time-series foundation models need fine-tuning?

**Wind power forecasting with PatchTST and Chronos.** DATA612 Deep Learning, University of Maryland, Fall 2026. Group 8: Simran Kharbanda (UID 122283671) and Tanmay Sharma (UID 121997234).

[![verify](https://github.com/Sim2200/wind-power-forecasting-chronos/actions/workflows/verify.yml/badge.svg)](https://github.com/Sim2200/wind-power-forecasting-chronos/actions/workflows/verify.yml)

[Project page](https://sim2200.github.io/wind-power-forecasting-chronos/) · [Report](docs/report/DATA612_PWS1_group8_final_report.pdf) · [Slides](docs/presentation/DATA612_PWS1_group8_presentation.pdf) · [Result tables](docs/analysis/ex03_tables.md) · [Findings](docs/analysis/ex03_findings.md) · [Command reference](docs/commands.md)

A wind farm operator needs the next ten hours of power, turbine by turbine. Should they train a small transformer on the farm's own history, use a pretrained time-series foundation model as it is, or fine-tune that model on the farm's data? We built a PatchTST from the paper and trained it from scratch, and ran Chronos-T5 zero-shot, fully fine-tuned and fine-tuned with LoRA, on 134 turbines at 5%, 25% and 100% of the training data, three seeds each, one shared scorer, three held-out periods.

## What we found

- **Long horizons.** On two of the three held-out periods the from-scratch models beat zero-shot Chronos by 3 to 10% MASE at 6 to 10 hours ahead. On the calmest period zero-shot Chronos and persistence beat them by 2 to 7%.
- **One hour ahead.** Nothing beats the last reading.
- **Fine-tuning.** Full fine-tuning moves Chronos by at most 3 to 5%, LoRA by nothing measurable, and fine-tuning on seven turbines makes it worse. The fine-tune that scores best is the one whose weights moved least.
- **Cost.** Training PatchTST and fine-tuning Chronos cost about the same GPU time; Chronos then pays five times more at inference for its sampled forecasts.

![Three held-out periods at H = 36 and 64](docs/figures/ex03_periods.png)

| Model (100% of training data) | Val H=6 | Val H=36 | Val H=64 | Test H=6 | Test H=36 | Test H=64 |
|---|---|---|---|---|---|---|
| PatchTST (quantile) | 0.273 | 0.551 | 0.628 | 0.265 | 0.506 | 0.602 |
| LSTM | 0.272 | **0.542** | **0.616** | 0.259 | 0.501 | 0.609 |
| Chronos-small, full fine-tune | 0.264 | 0.594 | 0.706 | 0.235 | 0.462 | 0.571 |
| Chronos-small, LoRA r8 | 0.266 | 0.595 | 0.702 | 0.238 | 0.473 | 0.590 |
| Chronos-small, zero-shot | 0.267 | 0.593 | 0.698 | 0.239 | 0.473 | 0.590 |
| Chronos-base, full fine-tune (2 GPUs) | **0.261** | 0.587 | 0.697 | **0.233** | **0.457** | 0.568 |
| Persistence | 0.263 | 0.605 | 0.724 | 0.235 | 0.458 | **0.564** |

MASE, mean over three seeds; 1.0 means "as good as repeating yesterday". The full tables with WQL, MAE, standard deviations and cost per run are in [docs/analysis/ex03_tables.md](docs/analysis/ex03_tables.md).

## Setup

| | |
|---|---|
| Data | [SDWPF](https://arxiv.org/abs/2208.04360) (Baidu KDD Cup 2022): 134 turbines, 10-minute readings, 245 days. Chronological split of 171 / 25 / 49 days; two extra folds give three held-out periods. |
| From scratch | PatchTST implemented from the paper (RevIN, patching, nine-quantile head, 3.06M parameters; reproduces the paper's ETTh1 numbers within 0.5%) and a two-layer LSTM with the same head. |
| Pretrained | Chronos-T5-small (46M) and base (201M): zero-shot, full fine-tuning with Chronos' own trainer, LoRA rank 8 through PEFT, DDP on two V100s for the base model. |
| Baselines | Persistence and seasonal naive. |
| Metrics | MASE, WQL and MAE at 1 h, 6 h and 10.7 h ahead on identical forecast origins, paired bootstrap intervals, cost in Slurm service units. |
| Compute | 46-cell grid as one Slurm array on UMD's Zaratan V100s, about 108 SU. |

## Reproduce

Everything in the report comes from `scripts/reproduce.sh`. The committed `results/` hold the grid of 2026-11-19 to 2026-11-23, so without a GPU you can check that the tables and figures follow from them; with Zaratan you can re-run the experiments themselves.

**On a laptop (no GPU, about a minute):**

```bash
git clone https://github.com/Sim2200/wind-power-forecasting-chronos
cd wind-power-forecasting-chronos
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt torch matplotlib && pip install -e .

bash scripts/reproduce.sh verify
```

`verify` runs the test suite, rebuilds every metric table and figure from `results/` into a temporary directory and compares them with the committed `docs/analysis/ex03_tables.md` and `docs/figures/`. It ends with `verify: OK`. The same stage runs on GitHub Actions on every push to `main` (badge above). Intel Macs need `torch==2.2.2`, `numpy<2`, `pyarrow<21`, `transformers>=4.56`.

The live demo runs on the same setup: zero-shot Chronos on one turbine window, scored against persistence, about ten seconds on a laptop CPU.

```bash
python scripts/demo/forecast_one.py --turbine 76 --origin-index 56 --sweep 30
```

**From raw data (Zaratan):** the same script has four more stages that redo the experiments. Run `bash scripts/setup_env.sh` once first; [docs/zaratan_setup.md](docs/zaratan_setup.md) covers login, allocation and the smoke test.

| stage | where | what it does | time |
|---|---|---|---|
| `bash scripts/reproduce.sh data` | laptop or Zaratan | download SDWPF (1.0 GB, checksummed), clean, split, export the Chronos training files, score the baselines | 15 min |
| `bash scripts/reproduce.sh train` | Zaratan | the 46-cell grid as one Slurm array on the V100s | 2 to 4 h wall, about 108 SU |
| `bash scripts/reproduce.sh collect` | Zaratan | every run's record and the seed summaries into `results/`, with SU from `sacct` | 1 min |
| `bash scripts/reproduce.sh analysis` | anywhere | the metric tables and every figure from `results/` | 1 min |
| `bash scripts/reproduce.sh verify` | anywhere | tests, then tables and figures rebuilt and compared with the committed ones | 1 min |

Each stage's scripts, configs and outputs are described in [docs/commands.md](docs/commands.md).

## Repository layout

```
src/wpf/            package: data pipeline, models, training, Chronos evaluation, LoRA, metrics, grid runner, report
configs/            one JSON or YAML per run (PatchTST, LSTM, Chronos fine-tune, LoRA, DDP, folds)
slurm/              sbatch scripts for Zaratan
scripts/            reproduce.sh, data download, analysis and plotting, the live demo
results/            every run's metrics and the grid table (committed)
docs/               project page, figures, result tables and findings, slides, interim report, proposal
tests/              192 pytest tests
```

## References

- Nie et al. *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers.* ICLR 2023.
- Ansari et al. *Chronos: Learning the Language of Time Series.* TMLR 2024.
- Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
- Zhou et al. *SDWPF: A Dataset for Spatial Dynamic Wind Power Forecasting over a Large Turbine Array.* Scientific Data 2024.
- Kim et al. *Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift.* ICLR 2022.
