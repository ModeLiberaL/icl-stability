# Data Directory

This directory is intentionally empty in the repo. Datasets are downloaded at
runtime via the HuggingFace `datasets` library and cached under
`~/.cache/huggingface/`.

## Datasets used

| Use | Source | Split | Size used |
|---|---|---|---|
| Training (instruction mixture) | `cais/mmlu`, config `all` | `auxiliary_train` (5,000) + `dev` for k-shot demos | 5,000 train items |
| Training (chain-of-thought) | `gsm8k`, config `main` | `train` (2,000 sampled) | 2,000 train items |
| MMLU eval probe | `cais/mmlu` | `validation`, stratified over 57 subjects | 240 items |
| GSM8K eval probe | `gsm8k` | `test` | 50 items |
| ICS probe (eval set) | constructed from MMLU `validation` (seed=42) | derived | 500 (D1, D2, query) triples |
| F_KL regulariser set | constructed from MMLU `validation` (seed=99) | derived | 500 triples (disjoint from eval) |

The MMLU validation split is large enough that two seed-disjoint samples of
500 triples have negligible overlap; the seeds 42 and 99 are fixed and
hard-coded to keep the F_KL contamination fix reproducible.

## Pre-downloading (optional)

If your training environment has limited network access during the run, you
can pre-warm the cache:

```bash
python -c "from datasets import load_dataset; load_dataset('cais/mmlu', 'all'); load_dataset('gsm8k', 'main')"
```

The first run of `scripts/run_e1.py` or `scripts/run_e2.py` will download
both datasets if the cache is missing.

## Custom data

If you wish to substitute another QA dataset, replace
`src/data/mmlu_loader.py` with a loader that returns a `DataLoader` yielding
batches with the keys `input_ids`, `attention_mask`, `labels`, and
(for evaluation) `answer_idx`. The ICL eval set construction
(`src/data/icl_eval_set.py`) only needs a list of items with
`question`, `choices`, `answer`, and `subject` fields.

## Llama-2 access

The base model is `meta-llama/Llama-2-7b-hf`, gated on HuggingFace. Accept
the licence at <https://huggingface.co/meta-llama/Llama-2-7b-hf> and
authenticate with `huggingface-cli login` before launching training. Any
other 32-layer LLaMA-style 7B base model can be substituted by overriding
`model.name` in `configs/base.yaml`; the code does not assume Llama-2
specifically beyond the layer attribute names in `src/training/layer_freezing.py`.
