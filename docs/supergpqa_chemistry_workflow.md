# SuperGPQA Chemistry Workflow (GBS>=32)

This workflow is prepared for the settings you requested:

- global batch size >= 32
- epoch >= 4
- support for packing on/off
- estimate steps before running

## 1) Estimate training steps first

```bash
python tools/estimate_supergpqa_training_steps.py \
  --field Chemistry \
  --global-batch-sizes 64,32,16,8 \
  --epochs 4,8 \
  --packing both
```

Default assumptions:

- retention rate: `413/630` (from the current Mechanics run)
- pack factor: `1667/3304` (from current packed/unpacked r8 logs)

You can override assumptions if needed, for example:

```bash
python tools/estimate_supergpqa_training_steps.py \
  --field Chemistry \
  --retention-rate 0.62 \
  --pack-factor 0.50 \
  --global-batch-sizes 32 \
  --epochs 4,6,8 \
  --packing both
```

## 2) Prepare + RFT + convert

The script below uses `FIELD=Chemistry` by default.

```bash
bash usage/run_supergpqa_chemistry_prepare_rft_convert.sh
```

Common knobs:

```bash
MODEL_NAME=dv31_local \
RESPONSES_PER_PROMPT=8 \
MAX_ATTEMPTS=32 \
EARLY_STOP_ATTEMPTS=8 \
BATCH_SIZE=32 \
MAX_WORKERS=16 \
bash usage/run_supergpqa_chemistry_prepare_rft_convert.sh
```

## 3) SFT training (xpuyu)

Default profile in this script:

- `PACKING_MODE=on`
- `GLOBAL_BATCH_SIZE=32`
- `EPOCHS_R1=8 EPOCHS_R2=8 EPOCHS_R4=8 EPOCHS_R8=8`
- `HF_INTERVAL_R1=-1 HF_INTERVAL_R2=0.5 HF_INTERVAL_R4=0.25 HF_INTERVAL_R8=0.125`

This profile is chosen so that `r1` can cross ~100 steps under pack-on assumptions.

Checkpoint policy follows your request:

- `r1`: final checkpoint only
- `r2`: save around midpoint and final
- `r4`: save around quarter points and final
- `r8`: save denser checkpoints and final

```bash
bash usage/run_supergpqa_chemistry_train_xpuyu.sh
```

If you want pack-off comparison with epoch 4:

```bash
PACKING_MODE=off \
GLOBAL_BATCH_SIZE=32 \
EPOCHS_R1=4 EPOCHS_R2=4 EPOCHS_R4=4 EPOCHS_R8=4 \
RUN_TAG=gb32_packoff_e4 \
bash usage/run_supergpqa_chemistry_train_xpuyu.sh
```

The script writes checkpoint mapping to:

- `.../checkpoint_manifest.tsv`

## 4) gbench evaluation with fixed LLM judge

```bash
bash usage/run_supergpqa_chemistry_gbench.sh
```

The script reads checkpoints from `checkpoint_manifest.tsv` and evaluates all r-buckets.

## 5) Why keep pack ON by default

Pack-on is the default because it improves token efficiency:

- less padding waste per update
- higher effective token density per step
- usually better compute efficiency for mixed-length CoT data

Pack-off is still supported for ablation when you want more optimizer steps per epoch.
