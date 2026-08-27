# Fixed-Source Rejection Sampling

Minimal code release for **When Does Generating More Help? Disentangling
Fixed-Source Synthesis from Source Expansion in Synthetic Data Scaling**.

This repository exposes the paper's core pipeline:

1. deterministically prepare Mathematics and Physics from SuperGPQA;
2. sample responses from an OpenAI-compatible teacher until `r` responses pass an LLM judge;
3. convert the judge-approved pool into nested `r=1,2,4,8,16,32` SFT sets; and
4. aggregate per-response judge decisions into mean@8.

It is deliberately a **minimal reference implementation**, not a package for
reproducing every training run in the paper. Internal training infrastructure,
model checkpoints, full response pools, and raw evaluation logs are not included.

## Quick smoke test

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'

python tools/convert_batch_rft_complete_to_sft.py \
  --input-file examples/toy_complete.jsonl \
  --output-dir outputs/toy_sft \
  --response-counts 1,2,4

python tools/summarize_mean_at_k.py \
  --input-file examples/toy_eval.jsonl \
  --output-file outputs/toy_mean8.csv
```

The toy files contain authored examples and pre-recorded judge decisions. They
exercise the data pipeline without requiring a model endpoint.

## Prepare the paper domains

SuperGPQA is downloaded from its official Hugging Face repository at a pinned
revision. The raw questions are not mirrored here.

```bash
python tools/prepare_supergpqa_domain.py --field Mathematics --output-dir outputs/supergpqa
python tools/prepare_supergpqa_domain.py --field Physics --output-dir outputs/supergpqa
```

Expected split counts are recorded in `data/manifests/`.

## Online rejection sampling

Copy `.env.example` to `.env`, export the variables, and run:

```bash
set -a
source .env
set +a

python inference_batch-RFT_snippet.py \
  --model_name openai_compatible \
  --input_file outputs/supergpqa/mathematics/rft_train.jsonl \
  --output_file outputs/math/complete.jsonl \
  --partial_output_file outputs/math/partial.jsonl \
  --responses_per_prompt 4 \
  --max_attempts 32 \
  --early_stop_attempts 16 \
  --batch_size 32 \
  --max_workers 8 \
  --judge_module judge_llms.llm_judge_snippet \
  --judge_function llm_as_judge_function
```

`complete.jsonl` contains only responses accepted by the configured LLM judge.
The repository never infers correctness from a parsed option letter.

## Training

Generated SFT sets use the standard `messages` schema and are framework-neutral.
The paper's public training protocol is in `configs/training_reference.yaml`.
[XTuner](https://github.com/InternLM/xtuner) is one recommended open-source SFT
framework, but it is not required.

## Evaluation

We use [GBench](https://github.com/guox18/GBench), our open-source framework for
QA-style evaluation, to run model inference, apply LLM-judge correctness checks,
and report metrics including mean@8. The small
`tools/summarize_mean_at_k.py` utility in this repository remains available for
offline aggregation of pre-recorded judge decisions.

## Released data

- deterministic split specifications and counts for SuperGPQA Mathematics and Physics;
- construction statistics for the mixed-STEM robustness setting;
- a toy judge-approved response pool; and
- compact RQ1 aggregate results in `results/rq1_response_scaling.csv`.

See `DATA_CARD.md` and `REPRODUCIBILITY.md` for scope and provenance.

## License and citation

Code in this repository is MIT licensed. Dataset and model licenses remain with
their respective owners. If you use the SuperGPQA preparation pipeline, cite
SuperGPQA and comply with its ODC-BY attribution requirements and referenced
upstream licenses.

Please cite the paper and the third-party tools listed in `CITATION.cff`.
