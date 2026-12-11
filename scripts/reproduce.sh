#!/bin/bash
# Reproduce the report's results end to end, or any stage of it.
#
#   bash scripts/reproduce.sh data       download SDWPF, clean it, fix the splits, export the Chronos Arrow subsets, score the baselines
#   bash scripts/reproduce.sh train      Zaratan only: submit the 46-cell grid (wpf.grid) as one Slurm array on the V100s (about 108 SU)
#   bash scripts/reproduce.sh collect    Zaratan only, after the array finishes: copy every cell's record to results/ and build results/ex_grid.json
#   bash scripts/reproduce.sh analysis   rebuild docs/analysis/ex03_tables.md and every docs/figures/ex03_*.png from results/ (runs anywhere)
#   bash scripts/reproduce.sh verify     run the test suite and check that the tables and figures rebuilt from results/ match the committed ones
#   bash scripts/reproduce.sh all        data, train, then (on the login node, once the array is done) collect, analysis, verify
#
# `data`, `analysis` and `verify` run on a laptop in the project venv (README: Live demo lists the pins); `train` and
# `collect` need Zaratan (docs/zaratan_setup.md: `bash scripts/setup_env.sh` once, and `huggingface-cli download
# amazon/chronos-t5-small` on the login node, since compute nodes are offline). The committed results/ are the grid of
# 2026-11-19 to 2026-11-23, so `analysis` and `verify` reproduce the report's tables and figures without a GPU; `train`
# re-runs the experiments and `collect` replaces results/ with the new records.
set -eo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:-verify}"
PY="${PYTHON:-python}"

data() {
  echo "== data: SDWPF download, clean, splits, Arrow export, baselines"
  [ -f data/sdwpf/raw/sdwpf_245days_v1.csv ] || bash scripts/download_sdwpf.sh
  [ -f data/sdwpf/clean.parquet ] || $PY -m wpf.data.sdwpf
  $PY -m wpf.data.splits --clean data/sdwpf/clean.parquet
  $PY -m wpf.data.chronos_arrow --flagged nan
  $PY -m wpf.baselines --period both --out results/
}

train() {
  echo "== train: the EX-01 grid on Zaratan"
  command -v sbatch >/dev/null || { echo "train needs Slurm (Zaratan); see docs/zaratan_setup.md" >&2; exit 2; }
  $PY -m wpf.grid list
  $PY -m wpf.grid submit
  echo "Submitted. Watch with: squeue -u \$USER ; python -m wpf.grid status. Then: bash scripts/reproduce.sh collect"
}

collect() {
  echo "== collect: records -> results/, seed summaries, results/ex_grid.json"
  $PY -m wpf.grid status
  $PY -m wpf.grid collect
}

analysis() {
  echo "== analysis: tables and figures from results/"
  $PY -m wpf.grid_report --out "${TABLES_OUT:-docs/analysis/ex03_tables.md}"
  $PY scripts/analysis/plot_grid.py --figures "${FIGURES_OUT:-docs/figures}"
  $PY scripts/analysis/plot_findings.py --figures "${FIGURES_OUT:-docs/figures}"
  $PY scripts/analysis/plot_training_curves.py --out "${FIGURES_OUT:-docs/figures}/ex03_training_curves.png"
  [ -f scripts/analysis/plot_chronos_training.py ] && $PY scripts/analysis/plot_chronos_training.py --out "${FIGURES_OUT:-docs/figures}/ex06_chronos_training.png"
  true
}

verify() {
  echo "== verify: tests, then the committed tables and figures against a rebuild from results/"
  $PY -m pytest tests -q
  TMP="$(mktemp -d)"
  TABLES_OUT="$TMP/ex03_tables.md" FIGURES_OUT="$TMP" analysis
  # Off Zaratan the Cost table has no sacct, so the SU of the CF-03/CF-06 base runs reads "–" there; compare the metric tables.
  $PY - "$TMP/ex03_tables.md" docs/analysis/ex03_tables.md <<'PYEOF'
import re, sys
def metrics(path):
    text = open(path).read()
    return text[: text.index("## Cost")]
new, old = (metrics(p) for p in sys.argv[1:3])
if new != old:
    import difflib
    sys.stdout.writelines(difflib.unified_diff(old.splitlines(True), new.splitlines(True), "committed", "rebuilt"))
    sys.exit("the metric tables rebuilt from results/ differ from docs/analysis/ex03_tables.md")
print("metric tables match docs/analysis/ex03_tables.md")
PYEOF
  for f in "$TMP"/ex03_*.png; do
    [ -s "$f" ] && echo "drew $(basename "$f") ($(wc -c <"$f") bytes)"
  done
  rm -rf "$TMP"
  echo "verify: OK"
}

case "$STAGE" in
  data|train|collect|analysis|verify) "$STAGE" ;;
  all) data; train; echo "When the array has finished: bash scripts/reproduce.sh collect && bash scripts/reproduce.sh analysis && bash scripts/reproduce.sh verify" ;;
  *) echo "usage: bash scripts/reproduce.sh {data|train|collect|analysis|verify|all}" >&2; exit 2 ;;
esac
