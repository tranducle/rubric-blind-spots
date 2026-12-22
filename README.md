# When rubric scores hide critical failures in human-AI evaluation

**Thanh Tai Duong and Tran Duc Le** contributed equally.

A submission can pass even if its answer is wrong. In 227 held-out CollabSkill sessions, the published score passed 14 submissions with correctness below 60. Both the hard cutoff and Soft-Veto blocked those 14 passes at a total score threshold of 70.

HumanAgencyBench poses a different problem. A panel can agree on a final score while disagreeing about which violations occurred. On 457 of 540 held-out responses, the mean human score differed from the score obtained by counting each violation flagged by at least half the raters.

## Reproduce the counts

The repository includes the score tables, group assignments and reference results. The analyses run locally on a CPU. No model calls or dataset downloads are needed.

Use Python 3.14 in a virtual environment. From the repository root, run

```sh
python -m pip install -r requirements.txt
python -m pytest -q
```

The [tests](tests/test_scores.py) calculate the counts above directly from the score tables. The [reproduction guide](REPRODUCIBILITY.md) covers the full analysis, uncertainty estimates, symbolic checks and figure data.

## Explore the results

- [CollabSkill scores](data/sessions.jsonl) contain the criterion marks, published totals and a log availability indicator.
- [HumanAgencyBench ratings](data/ratings.jsonl) contain scores and deduction codes from four automated judges, plus human ratings where available.
- [Analysis results](results/analysis.json) give the estimates by sample, scoring rule and evaluation target. The [figure tables](results/figures) supply the plotted values for Figures 2 through 6.
- [Scoring identities](results/identities.json) report the symbolic checks and numerical examples.

## Citation and reuse

Please cite Thanh Tai Duong and Tran Duc Le, *When rubric scores hide critical failures in human-AI evaluation*, and the datasets you use. [CITATION.cff](CITATION.cff) provides the software citation.

The authors release the [code under MIT](LICENSE) and their original data products under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source datasets retain their own terms. [Data sources and permissions](DATA.md) describes what was extracted and how to credit each team.
