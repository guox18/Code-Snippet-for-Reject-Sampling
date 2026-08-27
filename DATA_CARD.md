# Data card

## Primary domains

The release supports two slices of `m-a-p/SuperGPQA`:

| Domain | Train | Dev | Test | Total |
|---|---:|---:|---:|---:|
| Mathematics | 1,833 | 383 | 406 | 2,622 |
| Physics | 2,010 | 377 | 458 | 2,845 |

The split is a deterministic hash of `uuid|seed`, using seed 42 and ratios
70/15/15. The pinned upstream revision is
`4430d4458112c7d4497fdcf94d7cc223313d6acf`.

SuperGPQA is distributed by its authors under ODC-BY. It is a composite dataset
and its card requires users to attribute and comply with the licenses of
referenced source datasets. For this reason, this repository distributes split
specifications and a downloader/converter, not a mirror of question text.

## Judge-approved response pools

`complete.jsonl` is produced by the rejection-sampling runner. Its `responses`
field contains only candidates accepted by the configured LLM judge. Downstream
allocation, selection, or SFT conversion may operate on this pool, but must not
replace the judge with option-letter parsing as a correctness signal.

Full paper response pools are not included in this minimal release.

## Mixed STEM

The heterogeneous-source check uses the STEM split of
`nvidia/Nemotron-Post-Training-Dataset-v2`. This repository provides only the
reported construction statistics. Users must obtain the source data directly
and follow its current license and terms.

## Toy fixtures

Files under `examples/` are newly authored pipeline fixtures. They are not part
of SuperGPQA, were not used for paper results, and should not be used as a
benchmark.
