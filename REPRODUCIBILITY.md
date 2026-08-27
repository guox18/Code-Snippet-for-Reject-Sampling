# Reproducibility scope

This v0.1 release is intended to make the central data-construction logic
inspectable and runnable. It includes deterministic domain preparation,
sample-until-r-correct rejection sampling with an LLM judge, nested SFT bucket
construction, mean@8 aggregation, reference hyperparameters, and compact RQ1
results.

It does not claim bit-exact reproduction of every paper run. The following are
not released: internal orchestration, the internal SFT wrapper, model services,
checkpoints, full response pools, raw evaluation logs, and temporary experiment
scripts.

Model inference, LLM-judge correctness checks, and evaluation metrics including
mean@8 are implemented in our separately maintained open-source evaluation
framework, [GBench](https://github.com/guox18/GBench). The local aggregation
utility provides a lightweight way to recompute mean@8 from pre-recorded judge
decisions without installing the full evaluation framework.

The SFT files use a common `messages` schema so that users can train with
Transformers, XTuner, LLaMA-Factory, or another framework. XTuner is recommended
as one open-source option but is not required.

To audit the released portion:

1. run the offline smoke test;
2. rebuild Mathematics and Physics from the pinned SuperGPQA revision;
3. compare generated manifests with `data/manifests/`; and
4. use an LLM judge for any new correctness decisions.
