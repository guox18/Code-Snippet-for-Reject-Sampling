# SuperGPQA Mechanics RFT Workflow

This workflow is designed for easy domain switching with minimal changes.

## 0. Field hierarchy

Use:

```bash
python tools/prepare_supergpqa_domain.py --list-fields
```

Use `--show-subfields` to print subfield-level counts.

## 1. Prepare domain data

Default field is `Mechanics`:

```bash
bash usage/run_supergpqa_prepare.sh
```

Output directory (default):

- `data/supergpqa/mechanics/rft_train.jsonl`
- `data/supergpqa/mechanics/rft_dev.jsonl`
- `data/supergpqa/mechanics/rft_test.jsonl`
- `data/supergpqa/mechanics/eval_train.jsonl`
- `data/supergpqa/mechanics/eval_dev.jsonl`
- `data/supergpqa/mechanics/eval_test.jsonl`
- `data/supergpqa/mechanics/manifest.json`

## 2. Run batch RFT (fixed LLM judge)

Judge is fixed to `judge_llms.llm_judge_snippet.llm_as_judge_function`.

```bash
MODEL_NAME=qwen2_5_32b \
RESPONSES_PER_PROMPT=8 \
MAX_ATTEMPTS=32 \
EARLY_STOP_ATTEMPTS=8 \
bash usage/run_supergpqa_batch_rft.sh
```

If your default Python environment is missing `openai`, run with your ready-made env, e.g.:

```bash
conda run -n mix bash usage/run_supergpqa_batch_rft.sh
```

Outputs:

- `.../rft/complete.jsonl`
- `.../rft/partial.jsonl`

For SFT conversion, use `complete.jsonl` only.

## 3. Convert complete RFT outputs to r-scaled SFT sets

```bash
RESPONSE_COUNTS=1,2,4,8 \
bash usage/run_supergpqa_convert_sft.sh
```

Output structure:

- `.../sft_sets/r1/train.jsonl`
- `.../sft_sets/r2/train.jsonl`
- `.../sft_sets/r4/train.jsonl`
- `.../sft_sets/r8/train.jsonl`

Filtering is minimal: only empty responses are removed.

## 4. Build gbench config with fixed LLM judge

```bash
MODEL_KEY=qwen2_7b_instruct \
NUM_SAMPLES=8 \
bash usage/run_supergpqa_gbench_llmjudge.sh
```

Or generate config only:

```bash
python tools/create_gbench_llm_judge_config.py \
  --input-file data/supergpqa/mechanics/eval_test.jsonl \
  --config-out results/supergpqa/mechanics/gbench/qwen2_7b_instruct/gbench_config.yaml \
  --base-output-dir results/supergpqa/mechanics/gbench/qwen2_7b_instruct \
  --model-key qwen2_7b_instruct \
  --num-samples 8
```

## 5. Domain switching

To switch domain, only change `FIELD`:

```bash
FIELD=Physics bash usage/run_supergpqa_prepare.sh
FIELD=Physics bash usage/run_supergpqa_batch_rft.sh
FIELD=Physics bash usage/run_supergpqa_convert_sft.sh
FIELD=Physics bash usage/run_supergpqa_gbench_llmjudge.sh
```
