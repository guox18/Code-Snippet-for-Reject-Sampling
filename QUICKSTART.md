# Quickstart

## Offline

Run the two commands under **Quick smoke test** in the README. They require no
GPU and make only files under `outputs/`.

## Online

1. Serve a generator and a judge through OpenAI-compatible endpoints.
2. Copy `.env.example` to `.env` and set endpoint, model, and key values.
3. Prepare Mathematics or Physics with `tools/prepare_supergpqa_domain.py`.
4. Run `inference_batch-RFT_snippet.py` to create a judge-approved pool.
5. Run `tools/convert_batch_rft_complete_to_sft.py` to create nested SFT sets.

For meaningful experiments, use an LLM judge. The toy files are fixtures for
pipeline testing only and must not be interpreted as an alternative correctness
signal.
