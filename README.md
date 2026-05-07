# ICL Stability under Fine-Tuning — Reproducibility Code

Experiment code for the paper:
> **Attention Sensitivity Is Not Enough: Dissociating Attention-Level and Behavioural In-Context Learning under Fine-Tuning**
> Anonymous submission, AAAI 2027.

This repository contains **everything needed to reproduce the four-arm ablation** on Llama-2-7B reported in the paper. It does **not** contain the paper text.

---

## What this repo does

We measure two metrics on the same held-out probe set throughout fine-tuning:

| Metric | Definition | Bound |
|---|---|---|
| **ICS** (In-Context Sensitivity) | Mean Frobenius norm between last-token attention rows on *matched* vs *mismatched* demonstration prefixes, averaged over layers 8–16 | `[0, √2]` |
| **ICL-GAP** | Multiple-choice accuracy under matched prefix − accuracy under mismatched prefix | `[−1, 1]` |

We run **four training arms** (all from the same checkpoint, same data, same schedule):

| Arm | What is frozen | Auxiliary loss |
|---|---|---|
| `F_A` | Attention Q/K/V/O | none |
| `F_M` | MLP gate/up/down | none |
| `F_None` | nothing | none |
| **`F_KL`** | nothing | `L_total = L_CE − λ · ICS` |

**Key result**: `F_KL` saturates ICS to 1.413 (within 0.5 % of the √2 ceiling) while ICL-GAP stays near zero and MMLU accuracy drops from 0.371 → 0.279. Optimising an attention-level ICL proxy does not preserve behavioural ICL.

---

## Repository layout

```
icl-stability/
├── src/
│   ├── data/
│   │   ├── mmlu_loader.py          # MMLU tokenised DataLoader
│   │   ├── gsm8k_loader.py         # GSM8K tokenised DataLoader
│   │   └── icl_eval_set.py         # builds / caches (D1, D2, query, answer) triples
│   ├── models/
│   │   ├── model_loader.py         # Llama-2 / HuggingFace loader
│   │   └── attention_hooks.py      # forward hooks that materialise attention tensors
│   ├── probes/
│   │   └── ics_probe.py            # ICS computation + TransitionDetector
│   ├── training/
│   │   ├── trainer.py              # main training loop (E1 + E2)
│   │   ├── losses.py               # L_func_icl regulariser
│   │   ├── layer_freezing.py       # arm-specific requires_grad setup
│   │   └── calibration.py          # ECE + ICL-GAP evaluation
│   └── utils/
│       ├── config.py               # YAML loader with dotted-key overrides
│       └── logger.py               # JSONL append logger
├── configs/
│   ├── base.yaml                   # shared hyperparameters
│   ├── e1_transition_detection.yaml
│   └── e2_layer_freezing.yaml
├── scripts/
│   ├── run_e1.py                   # E1: phase-transition detection
│   ├── run_e2.py                   # E2: four-arm controlled ablation
│   ├── train.sh                    # one-command launcher (E1 then E2)
│   └── eval.sh                     # one-command evaluation of a saved checkpoint
├── data/
│   └── README.md                   # dataset instructions (downloaded at runtime)
├── results/
│   ├── results_summary.csv         # final-step scalars for all four arms
│   └── metrics_log.json            # full per-step trajectory (logged every 100 steps)
├── outputs/                        # created at runtime; gitignored
└── requirements.txt
```

---

## Hardware requirements

| Component | Used in the reported runs |
|---|---|
| GPU | 1 × NVIDIA RTX PRO 6000 Blackwell (96 GB) |
| CUDA | 12.4 |
| Python | 3.10 |
| Disk | ≥ 60 GB (model weights + datasets + checkpoints) |

Any single-GPU with ≥ 40 GB VRAM works. On 40 GB GPUs set `training.physical_batch_size: 2` and `training.gradient_accumulation_steps: 16` in `configs/base.yaml` to keep the effective batch size of 32 unchanged.

---

## Setup

```bash
git clone https://github.com/<your-org>/icl-stability.git
cd icl-stability

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

**Llama-2 access.** The base model (`meta-llama/Llama-2-7b-hf`) is gated on HuggingFace. Accept the licence at <https://huggingface.co/meta-llama/Llama-2-7b-hf> then:

```bash
huggingface-cli login
```

**Datasets** are downloaded automatically on first run via `datasets.load_dataset`. See `data/README.md` for details and pre-warming instructions for air-gapped environments.

---

## Quickstart — reproduce the headline result

```bash
# Train F_KL (the key arm), then evaluate.  Takes ~11 h on one Blackwell GPU.
bash scripts/train.sh F_KL 42
bash scripts/eval.sh outputs/e2/F_KL/checkpoint-5000 42
```

To reproduce all four arms (can be parallelised across GPUs):

```bash
for ARM in F_A F_M F_None F_KL; do
    bash scripts/train.sh "$ARM" 42
done
```

---

## Step-by-step reproduction

### 1 — E1: phase-transition detection (~6 h)

E1 trains from the pretrained checkpoint, monitors the ICS probe every 50 steps, and saves a **transition checkpoint** when ICS rises > 15 % above the pretrained baseline for two consecutive probe windows. All four E2 arms branch from this checkpoint.

```bash
python scripts/run_e1.py \
    --config configs/e1_transition_detection.yaml \
    --base_config configs/base.yaml \
    --seed 42
```

Outputs written to `outputs/e1/`:
- `transition_checkpoint/` — model weights at step T\*
- `transition_meta.json` — T\*, baseline ICS
- `probe_log.jsonl` — ICS per eval step
- `ece_log.jsonl` — MMLU / GSM8K / ECE / ICL-GAP per eval step

### 2 — E2: four-arm ablation (~5 h per arm)

```bash
python scripts/run_e2.py \
    --config  configs/e2_layer_freezing.yaml \
    --base_config configs/base.yaml \
    --arm F_KL \
    --transition_checkpoint_dir outputs/e1/transition_checkpoint \
    --seed 42
```

Each arm writes to `outputs/e2/<ARM>/`:
- `checkpoint-{500,1000,...,5000}/`
- `probe_log.jsonl`, `ece_log.jsonl`

### 3 — Evaluate a saved checkpoint

```bash
bash scripts/eval.sh outputs/e2/F_KL/checkpoint-5000 42
# → results/eval_F_KL.csv  +  results/eval_F_KL.json
```

---

## Probe-contamination fix (important for F_KL)

The `F_KL` regulariser and the ICS eval probe must use **disjoint** ICL pair sets. This repo uses:

| Set | Seed | Size | Purpose |
|---|---|---|---|
| eval ICL set | 42 | 500 triples | ICS + ICL-GAP measurement |
| train-regulariser set | 99 | 500 triples | `L_func_icl` gradient signal |

Both seeds are pinned in `configs/e2_layer_freezing.yaml` under `regularisation.icl_train_seed`. Changing seed 99 to 42 reproduces the contaminated `F_KL_v1` run (ICS peaks above the √2 ceiling, trivially inflated metric); the paper's appendix documents that postmortem.

---

## Expected results at step 5,000

| Arm | ICS ↑ | ICL-GAP ↑ | MMLU acc ↑ | ECE ↓ |
|---|---|---|---|---|
| Pretrained baseline | 0.516 | — | — | — |
| `F_A` | 0.492 | +0.025 | 0.338 | 0.434 |
| `F_M` | 0.482 | +0.005 | 0.342 | 0.406 |
| `F_None` | 0.500 | +0.035 | 0.375 | 0.407 |
| **`F_KL`** | **1.413** | **−0.010** | **0.279** | 0.231 |

ICS ceiling: √2 ≈ 1.4142. The three unregularised arms preserve ICS within ±0.04 of baseline. `F_KL` saturates ICS while ICL-GAP stays near zero. The full per-step trajectory is in `results/metrics_log.json`.

---

## Configuration reference

All hyperparameters live in `configs/`. Override any field on the command line using dotted keys:

```bash
python scripts/run_e2.py --arm F_KL --lambda_kl 0.1   # override λ
```

Key fields in `configs/base.yaml`:

```yaml
model:
  name: "meta-llama/Llama-2-7b-hf"
  dtype: "bfloat16"
  flash_attention: false          # must stay false: we need materialised attention

training:
  lr: 2.0e-5
  max_steps: 5000
  physical_batch_size: 4
  gradient_accumulation_steps: 8  # effective batch = 32

probe:
  layers: [8, 9, 10, 11, 12, 13, 14, 15, 16]
  eval_every_steps: 100
  icl_eval_set_size: 500
```

---

## Licence

Code: MIT.
Llama-2 weights are subject to Meta's Llama-2 Community License and are not redistributed here.
