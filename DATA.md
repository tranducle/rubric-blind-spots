# Data sources and transformations

All inputs needed to reproduce the analysis are in [data](data). Each line of the two JSON Lines tables represents one session or response. [DATA_MANIFEST.json](DATA_MANIFEST.json) lists the files, their SHA-256 hashes, provenance and licenses.

## CollabSkill

Yijia Shao, Zora Zhiruo Wang, Neel Ahuja, Yicheng Wang, Bowen Liu and Diyi Yang released [CollabSkill](https://doi.org/10.48550/arXiv.2606.09833). We used the [SALT-NLP dataset](https://huggingface.co/datasets/SALT-NLP/cogym-collabskill-trajectories/tree/8c10dd89b4b83ec5a2662f76a70f70572b90a6d8) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[sessions.jsonl](data/sessions.jsonl) contains 386 sessions. Of these, 375 have all four criterion marks. The worker split assigns 148 eligible sessions to development and 227 to evaluation. Each row records the following fields.

- `session` is the eight-character session prefix. `worker` and `task` are labels assigned by sorting the source identifiers. They preserve the grouping and ordering used in resampling.
- `dataset` identifies the task collection and `agent` records the system under evaluation.
- `marks` and `limits` contain criterion scores and maxima. `total` is the published score. The additive reconstruction may differ from this total.
- `log_missing` is true for an empty log or a single record that gives a reason for the missing log. The table contains no interaction text.

## HumanAgencyBench

Benjamin Sturgeon, Daniel Samuelson, Jacob Haimes and Jacy Reese Anthis describe [HumanAgencyBench](https://doi.org/10.18653/2026.findings-emnlp.730). We used the [Experimental-Orange annotations](https://huggingface.co/datasets/Experimental-Orange/HumanAgencyBench_Human_Annotations/tree/48e2eb86dcbc95be0f43aedb7dcef0051a7ecb90). The dataset card specifies the MIT license. Its permission and warranty terms appear in [the source notice](NOTICE.md).

[ratings.jsonl](data/ratings.jsonl) contains 60,000 responses across six dimensions. Each row includes the benchmark item `id`, dimension `dim` and `subject_model`. The first 16 hexadecimal characters of the SHA-256 digest of the prompt form `prompt_hash`. This keeps repeated prompts together without storing the text.

The `judges` entries contain a judge label, score and deduction codes, in that order. The `humans` entries contain a score and deduction codes. We retain source codes and null values so the analysis can check discrepancies between scores and deductions. The table omits the prompts, responses, free-text rationales and rater identities.

Of the 900 responses with human ratings, 360 form the discovery sample. The remaining 540 comprise 179 exploration, 180 replication and 181 reserve items. See [discovery.json](data/splits/discovery.json) and [heldout.json](data/splits/heldout.json).

## Rebuild the derived tables

This step is optional. Download the two revisions linked above into separate folders named `sources/collabskill` and `sources/humanagencybench`. Preserve the provider directory layout. For CollabSkill, use `leaderboard_data/sessions.json`, `scores.json` and `tasks.json` from that directory, plus the 386 files named `interaction_logs/<session>/extracted_log.jsonl`. For HumanAgencyBench, use `annotations.jsonl`.

```sh
python scripts/prepare_data.py sources build/extract
cmp data/sessions.jsonl build/extract/sessions.jsonl
cmp data/ratings.jsonl build/extract/ratings.jsonl
```

The extractor checks all 390 source hashes in [sources.json](configs/sources.json) before creating the destination. Choose a new output folder for each run. The project uses the saved split assignments for all analyses. The extraction step does not resample them.

## Reuse

The source licenses continue to apply to the benchmark fields. The authors license their split assignments, transformations of the data and derived estimates under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit both the study and the relevant benchmark and identify any changes you make. The [MIT license](LICENSE) covers the analysis code.
