# ADA-OPRD: Adaptive Layer Weighting for On-Policy Representation Distillation

Junhao Zhu, Xubing Lin, Runhao Huang, Hanjun Du, Yuxuan Liao. Group 10, final project for CS 7650: Natural Language
Processing, Georgia Tech, Fall 2026.

This is the code for our report.

## Overview

**OPRD** (on-policy representation distillation) trains a **student** on its own rollouts by matching a **teacher**'s
hidden states at every layer. Its loss averages the per-layer distances $d_l$ with uniform weights, but $d_l$ grows
with depth: on our main pair, layers 20–28 carry 97% of the initial loss and layers 1–10 only 0.3%. We keep OPRD's
distances, data and optimizer and change only how the loss is split over the layers:

- **Static weights**: equal loss shares, or 60% on one section of layers, fixed from the first four steps of an OPRD run.
- **Layer subsets**: only some layers are supervised.
- **Dynamic weights**: equal loss shares at every step, and six other rules (robust gap, uncertainty, DWA, GradNorm,
  curriculum, outcome-aware).

We compare 18 weighting schemes with OPRD and top-16 OPD on a DeepSeek pair, and dynamic equal shares with OPRD on a
Llama-3.2-3B and a Qwen3-4B pair. Every run trains for 100 steps.

### Headline result

Keeping every layer at an equal share of the loss throughout training improves OPRD. Avg@16 (%) at step 100, mean of
AIME 2024, AIME 2025 and AMC, with the difference from OPRD and its 95% CI (paired bootstrap over problems):

| Setting (DeepSeek pair) | Avg@16 | $\Delta$ vs. OPRD [95% CI] | Gap closed |
|---|---|---|---|
| Student (step 0) | 37.6 | | |
| Teacher | 58.2 | | |
| OPRD (uniform) | 53.1 | | 75% |
| **Dynamic equal shares** | **55.1** | **+2.1 [+0.5, +3.8]** | **85%** |

The commands are in [Reproduce the headline result](#reproduce-the-headline-result); all other results are in
[Results](#results).

## Method

ADA-OPRD replaces OPRD's uniform average over the $L$ layers with a weighted sum:

```math
\mathcal{L}_{\mathrm{OPRD}} = \frac{1}{L} \sum_{l=1}^{L} d_l
\qquad\longrightarrow\qquad
\mathcal{L}_{\mathrm{ADA}} = \sum_{l=1}^{L} w_l \, d_l
```

Most settings choose a target share $p_l$ of the loss for each layer, with $\sum_l p_l = 1$, and set

```math
w_l = p_l \, \frac{\bar{d}}{\bar{d}_l},
\qquad
\bar{d} = \frac{1}{L} \sum_{k=1}^{L} \bar{d}_k ,
```

where $\bar{d}_l$ is an estimate of $d_l$. The total loss keeps OPRD's scale, so the learning rate stays the same. The
method names are those of `jobs/methods.sh`:

| Group | Method | Weights |
|---|---|---|
| OPRD | `uniform` | $w_l = 1/L$ |
| Static | `eqshare` | $p_l = 1/L$, $\bar{d}_l$ from the first four steps of an OPRD run |
| | `focus1_10`, `focus11_19`, `focus20_28` | the same, with 60% of the loss on that section |
| Layer subsets | `last28`, `deep20_28`, `mid11_19`, `shallow1_10`, `every4` | uniform on the subset, 0 elsewhere |
| Dynamic | `equal` | $p_l = 1/L$, $\bar{d}_l$ a moving average of $d_l$; uniform for the first four steps |
| | `gap_robust` | a softmax over each layer's remaining fraction of its initial distance, clipped and capped |
| | `uncertainty` | $w_l \propto e^{-s_l}$, $s_l$ learned ([Kendall et al., 2018](https://arxiv.org/abs/1705.07115)) |
| | `dwa` | $p_l$ from the rate at which $\bar{d}_l$ falls ([Liu et al., 2019](https://arxiv.org/abs/1803.10704)) |
| | `gradnorm` | $w_l \propto 1 / \bar{g}_l$, $\bar{g}_l$ the gradient norm of $d_l$ alone ([Chen et al., 2018](https://arxiv.org/abs/1711.02257)) |
| | `curriculum`, `curriculum_rev` | $p_l$ shifts from shallow to deep layers, or the reverse |
| | `outcome` | $p_l$ from how well $-d_l$ on a rollout predicts that the rollout is correct |
| OPD | `opd` | top-16 logit distillation, no layer loss |
| | `opsd` | the same, with the frozen initial student as teacher and the reference answer in its prompt (on-policy self-distillation, [Zhao et al., 2026](https://arxiv.org/abs/2601.18734)) |

The constants are the defaults in `layer_weighting/patch_launcher.py`; `layer_weighting/ada_weight_rules.py` has the
rules.

## Repository layout

| Path | Contents |
|---|---|
| `jobs/` | `submit.sh` (submits runs), `train.slurm` (one run, the baselines, or one checkpoint evaluation), `methods.sh`, `recipe.sh` and `pairs/` (settings), `prepare_oprd_src.sh` (builds the patched OPRD), `make_train_set.py` |
| `layer_weighting/` | The layer loss (`ada_layer_loss.py`), the weighting rules (`ada_weight_rules.py`, `ada_dynamic_weights.py`), the edits to OPRD (`apply_patch.py`, `patch_launcher.py`) and their checks (`check*.py`) |
| `analysis/` | `results_table.py` (accuracy tables), `training_cost.py` (cost table), `layer_shares.py` (Figure 2), `static_weights.py` |
| `tests/` | CPU tests of the rules, the job scripts and the analysis |
| `oprd/` | The unmodified OPRD code (branch `OPRD-Bridge` at `a63236c`): `verl/verl`, the launchers, and the training and test data |
| `env/` | Conda environment |

Nothing in `oprd/` is edited in place: each job verifies it against `MANIFEST.sha256`, copies it to `<run>/oprd_src`,
applies our edits there, prints the full diff to its log and runs the checks before it starts.

## Setup

### Environment

Linux with Slurm and NVIDIA GPUs (CUDA 12.8). From the directory that holds this README:

```bash
conda env create -f env/requirements.yml    # Python 3.12, PyTorch 2.8, vLLM 0.11, transformers 4.57
conda activate ada-oprd
pip install flash-attn==2.8.1 --no-build-isolation
```

Set these in every shell, or once in `jobs/env.local.sh` (see `jobs/env.local.sh.example`):

```bash
export ADA_ROOT=/path/to/this/directory       # the directory that holds this README
export OUT_DIR=$ADA_ROOT/outputs              # checkpoints, rollouts and run logs
export HF_HOME=/path/to/huggingface/cache     # will hold the models
export CONDA_BASE=/path/to/miniconda3         # the directory that contains bin/activate
export WANDB_MODE=offline                     # or run `wandb login` once and leave this unset
```

The jobs pass no account or partition; if your cluster needs them, set `SBATCH_ACCOUNT` and `SBATCH_PARTITION`, or pass
options to `submit.sh` after `--`.

### Models

All models are public. Download the revisions that `jobs/pairs/` expects (the first two are enough for the main pair):

```bash
export HF_HUB_OFFLINE=0   # jobs/env.sh turns downloads off
hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --revision ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562
hf download hbx/JustRL-DeepSeek-1.5B --revision 0637e4096c789c67f9eecbe8355e0bdeddede1c2
hf download unsloth/Llama-3.2-3B-Instruct --revision 006f5dcd1393c3add266de40994ba96225e9689d
hf download sunblaze-ucb/Llama-3.2-3B-Instruct-GRPO-MATH-1EPOCH --revision 275f9b44183d543dcd12d97b90c5b4f8fa268a62
hf download Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554
hf download nvidia/Nemotron-Research-GooseReason-4B-Instruct --revision 82197937b873740604d04f3df7bab0decefe5ab5
unset HF_HUB_OFFLINE
```

To use local directories instead, set `STUDENT_MODEL_PATH` and `TEACHER_MODEL_PATH` (DeepSeek), `LLAMA_*_MODEL_PATH` or
`QWEN3_*_MODEL_PATH`.

### Data

All data comes with the repository (`oprd/datasets/`, the files OPRD ships): DAPO-Math-17K for training, and AIME 2024,
AIME 2025, AMC (the 83-problem AIMO validation set, which OPRD's logs label `AMC23`) and MATH-500 for evaluation. The
first job builds the training set, which leaves out the 30 problems that overlap with a test set (17,887 remain).

### Check the build

Optional; runs on a CPU and ends with `all checks passed`:

```bash
cd "$ADA_ROOT" && source jobs/env.sh && source jobs/pairs/deepseek.sh && activate_env
python -B -m unittest discover -s tests
mkdir -p "$OUT_DIR/buildcheck" && source jobs/prepare_oprd_src.sh
prepare_oprd_src "$OUT_DIR/buildcheck/oprd_src" > "$OUT_DIR/buildcheck/diff.log"
check_oprd_src "$OUT_DIR/buildcheck/oprd_src" "$STUDENT_MODEL_PATH"
```

## Reproduce the results

Use a new shell for this section, with only the [Setup](#setup) variables set: exported settings override the recipe.
`bash jobs/submit.sh <pair> <method>...` submits one job per method; `DRY_RUN=1` prints the commands instead. The
evaluation jobs that a training job submits inherit its environment. A run that was preempted or ran out of time
resumes from its last checkpoint when it is resubmitted; on a cluster with short time limits, set `SAVE_FREQ=2`.

### Reproduce the headline result

First evaluate the untrained student and the teacher. Wait for this job: every later run of the pair reuses its scores.

```bash
cd "$ADA_ROOT"
bash jobs/submit.sh deepseek baselines
```

Then train OPRD and dynamic equal shares (one GPU with at least 80 GB each, about 4 A100-hours plus ten evaluation jobs):

```bash
bash jobs/submit.sh deepseek uniform equal
```

When the evaluation jobs have finished, print the table (settings not trained yet are left out):

```bash
cd "$ADA_ROOT" && source jobs/env.sh && activate_env
python analysis/results_table.py --out-dir "$OUT_DIR"
```

Rollouts and evaluations are sampled, so a rerun will not match to the decimal.

### The other settings

```bash
bash jobs/submit.sh deepseek eqshare focus1_10 focus11_19 focus20_28
bash jobs/submit.sh deepseek gap_robust uncertainty dwa gradnorm curriculum curriculum_rev outcome
bash jobs/submit.sh deepseek last28 deep20_28 mid11_19 shallow1_10 every4
bash jobs/submit.sh deepseek opd opsd
DATA_SEED=2 bash jobs/submit.sh deepseek eqshare    # second run of static equal shares, shuffled training set
```

The static methods use the weights of the reported runs, in `jobs/pairs/deepseek.sh`. For another pair, compute them
from its uniform run and add them to the pair's file:

```bash
python analysis/static_weights.py --out-dir "$OUT_DIR" --run <uniform run> [--section 11-19]
```

### The other pairs

Llama needs one GPU with more than 80 GB (we used H200s), Qwen3 about 300 GB of host memory:

```bash
bash jobs/submit.sh llama3b baselines           # wait for both baselines jobs
bash jobs/submit.sh qwen3_4b baselines -- --mem=300G
bash jobs/submit.sh llama3b uniform equal
bash jobs/submit.sh qwen3_4b uniform equal -- --mem=300G
python analysis/results_table.py --out-dir "$OUT_DIR" --pair llama3b
python analysis/results_table.py --out-dir "$OUT_DIR" --pair qwen3_4b
```

### Training cost

Two 10-step runs on the GPU type that trained `opd` (we used an A100-80GB):

```bash
bash jobs/submit.sh deepseek timing_uniform timing_deep20_28
python analysis/training_cost.py --out-dir "$OUT_DIR"
```

`timing_deep20_28` does not stack the unsupervised layers at all (`REP_DISTILLATION_LAYERS=20-28`), whereas `deep20_28`
gives them weight 0.

### Layer shares

```bash
python analysis/layer_shares.py --out-dir "$OUT_DIR" --run ada-r1distill1.5b-vanilla-uniform-s100
```

### OPRD's 500-step recipe

Four GPUs, the full DAPO-Math-17K file, validation inside training:

```bash
cd "$ADA_ROOT/jobs" && mkdir -p ../logs
TOTAL_TRAINING_STEPS=500 TRAIN_SET=dapo TEST_FREQ=20 SAVE_FREQ=50 KEEP_HF_EVERY=50 EVAL_CKPT_EVERY= \
  sbatch --export=ALL --job-name=oprd-r1distill1.5b-vanilla --gres=gpu:4 --cpus-per-task=32 --mem=450G train.slurm
```

## Results

All numbers below are from the report: Avg@16 (%) at step 100, one run per setting unless noted.

**Layer weighting on the DeepSeek pair.** Student DeepSeek-R1-Distill-Qwen-1.5B, teacher JustRL-DeepSeek-1.5B; mean of
AIME 2024, AIME 2025 and AMC.

| Setting | Step 100 | $\Delta$ vs. OPRD [95% CI] |
|---|---|---|
| Student (step 0) | 37.6 | |
| Teacher | 58.2 | |
| OPRD (uniform) | 53.1 | |
| *Equal shares* | | |
| static (mean of two runs) | 54.1 | +1.1 [−0.3, +2.5] |
| dynamic | **55.1** | **+2.1** [+0.5, +3.8] |
| *Depth emphasis, 60% on* | | |
| layers 1–10 | 51.9 | −1.1 [−2.7, +0.4] |
| layers 11–19 | 54.1 | +1.0 [−0.7, +2.8] |
| layers 20–28 | 53.7 | +0.6 [−1.2, +2.4] |
| *Dynamic weighting strategies* | | |
| robust gap | 53.0 | 0.0 [−2.0, +1.9] |
| uncertainty | 53.4 | +0.3 [−1.5, +2.1] |
| DWA | 53.2 | +0.2 [−1.2, +1.5] |
| GradNorm | 53.1 | 0.0 [−1.9, +1.9] |
| curriculum, shallow to deep | 53.7 | +0.7 [−0.6, +2.0] |
| curriculum, deep to shallow | 53.3 | +0.2 [−1.5, +1.9] |
| outcome-aware | 52.9 | −0.1 [−1.7, +1.5] |
| *Layer subsets, only* | | |
| layer 28 | 52.1 | −1.0 [−3.1, +1.1] |
| layers 20–28 | 53.3 | +0.2 [−1.6, +2.0] |
| layers 11–19 | 53.0 | −0.1 [−1.6, +1.5] |
| layers 1–10 | 42.5 | −10.5 [−13.8, −7.6] |
| every 4th layer | 52.3 | −0.7 [−2.5, +1.0] |
| OPD, top-16 logits | 53.7 | +0.7 [−1.2, +2.7] |
| OPSD, top-16 logits, answer hint | 38.9 | −14.2 [−17.8, −10.7] |

**Other pairs.** Llama: MATH-500; Qwen3: mean of AIME 2024, AIME 2025 and AMC. Equal: dynamic equal shares.

| Pair | Student | Teacher | OPRD | Equal | Gap closed (OPRD / Equal) |
|---|---|---|---|---|---|
| Llama-3.2-3B-Instruct ← its GRPO-MATH version | 41.1 | 50.9 | 50.8 | 50.7 | 98% / 98% |
| Qwen3-4B-Instruct-2507 ← GooseReason-4B | 63.9 | 72.2 | 68.9 | **70.9** | 60% / **84%** |

**Training cost** on one A100-80GB, median over steps 2–10. T.+U.: teacher forward pass and student update; Mem.: peak
GPU memory during the student update minus the memory in use at its start.

| Method | Step (s) | T.+U. (s) | Mem. (GiB) | 100 steps (A100-h) |
|---|---|---|---|---|
| OPRD, all 28 layers | 147 | 73 | +19 | $\approx 4.1$ |
| OPRD, layers 20–28 | 104 | 34 | +15 | |
| OPD, top-16 logits | 115 | 26 | +39 | 3.35 |
| OPSD, top-16 logits, answer hint | 154 | 37 | +42 | 4.47 |

OPRD's 100-step time is estimated from its token counts, because its runs shared GPUs; the script for that estimate is
not included.

## Acknowledgments

This project builds on [OPRD](https://github.com/ShenzhiYang2000/OPRD) ([paper](https://arxiv.org/abs/2606.06021)),
[verl](https://github.com/volcengine/verl) and [JustRL](https://github.com/thunlp/JustRL). We thank the authors for
releasing their code and models.
