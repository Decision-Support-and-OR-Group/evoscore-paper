# EvoScore

Code for the experiments of the paper *EvoScore: LLM-Guided Evolutionary Program
Search for Online Two-Dimensional Strip-Packing Heuristics*.

The repository holds the packing environment, the baselines, the search and the
experiment runners. It holds no results, figures or evolved programs: a run
writes them to `results/`, which is ignored by git.

## Contents

| Path | Content |
|---|---|
| `src/strip_packing/environment` | Strip-packing engine and episode simulation |
| `src/strip_packing/instances` | Instance classes and samplers |
| `src/strip_packing/heuristics` | Classical baselines and the adapter for scoring functions |
| `src/strip_packing/benchmark` | The 72 synthetic classes, instance pools, real-data setup |
| `src/strip_packing/funsearch` | The search: prompts, model switching, sandbox, warm starts, validation floor |
| `src/strip_packing/funsearch/_vendor` | FunSearch reference implementation (DeepMind, Apache 2.0), see `NOTICE` |
| `src/strip_packing/evaluation` | Metrics and comparison helpers |
| `scripts/` | Experiment runners and the statistics scripts |
| `data/real/real_logistics_items.json` | The 59 real item types of the logistics study |
| `tests/` | Unit tests |

## Installation

Python 3.10 or newer.

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest -q
```

The search calls language models through OpenRouter. Copy `.env.example` to
`.env` and set `OPENROUTER_API_KEY`. The tests need no key.

## Experiments

All commands are run from the repository root. Every runner is resumable: a
class that already has a selected program in the output directory is skipped.
The instance pools depend only on `--seed`, so `--seed 42` gives the same
evolution, validation and test instances as in the paper.

### Quick check

A small run on one class takes under a minute and costs a fraction of a cent:

```bash
.venv/bin/python scripts/run_benchmark_funsearch.py \
    --models google/gemini-2.5-flash-lite \
    --categories square_small_low_ar_var_low_area_var_n10 \
    --max-steps 14 --num-islands 4 \
    --n-episodes 20 --evolution-instances 20 --validation-instances 10 \
    --seed 42 --output-dir results/quick_check
```

The islands are reset after every `max-steps / 2` registered programs, and the
seeds count as registered programs. `--max-steps` must therefore be at least
twice `--num-islands`; a smaller value stops the search with an error during
seeding.

### Synthetic study, 72 classes (EvoScore and baselines)

```bash
.venv/bin/python scripts/run_benchmark_funsearch.py \
    --models deepseek/deepseek-v4-flash,google/gemini-2.5-flash-lite,qwen/qwen3-coder \
    --max-steps 100 --n-episodes 100 \
    --evolution-instances 100 --validation-instances 50 \
    --num-islands 12 --seed 42 \
    --output-dir results/benchmark_funsearch
```

`--list-categories` prints the 72 class names; `--categories a,b,...` restricts
a run to some of them. The per-episode results are written to
`results.csv` in the output directory. In the result files the evolved
heuristic of this run is recorded under the name `FunSearch` (the default of
`--discovered-name`); the statistics scripts rely on this name.

### FunSearch reference

The reference follows the original FunSearch recipe: one seed heuristic in every
island, one model, no distribution context and no validation floor. The script
splits the 72 classes into parallel shards and the second command merges them.

```bash
scripts/run_model_comparison.sh fs_gemini
.venv/bin/python scripts/merge_model_comparison.py results/model_comparison_20261105
```

### Real logistics data, fitted and direct

```bash
.venv/bin/python scripts/run_benchmark_real_data.py \
    --models deepseek/deepseek-v4-flash,google/gemini-2.5-flash-lite,qwen/qwen3-coder \
    --seed 42 \
    --output-dir results/benchmark_real_data
```

The same script accepts `--single-seed Best-Fit --no-rotate --no-context
--no-validation-floor` for the FunSearch reference on the real data.

### Statistics

| Script | Output |
|---|---|
| `scripts/analyze_by_dimension.py --summary <summary.csv>` | Utilization by design factor |
| `scripts/compute_paper_stats.py` | Paired tests and the fitted-versus-direct equivalence test |
| `scripts/analyze_real_data_funsearch.py` | FunSearch reference against EvoScore on the real holdout |

The statistics scripts read the result files of the runs above. Their default
input paths are the constants at the top of each script and may need to be
changed to the chosen output directories.

## Reproducibility

The instance pools, the baselines and the evaluation are deterministic for a
given seed. The search is not: the language models are sampled at a temperature
above zero and the hosted models change over time, so a new run produces
different programs and slightly different utilization values than those
reported in the paper.

## Third-party code

See `NOTICE`.
