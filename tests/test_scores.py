"""Recompute the study counts from the score tables."""

import json
from statistics import mean
from pathlib import Path

import pytest

from experiments.analyze import CANON_CS, DED_WEIGHTS, hard_gate, soft_veto
from scripts.compare_results import compare
from scripts.export_figures import export_all

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "total,correctness,expected", [(26, 65, 26), (86, 65, 65), (88, 70, 79), (90, 75, 90)]
)
def test_soft_veto_preserves_deductions(total, correctness, expected):
    assert soft_veto(total, correctness) == expected


def test_worker_holdout():
    split = load(DATA / "splits/workers.json")["user_to_split"]
    train, heldout = set(), set()
    counts = [0, 0, 0]
    n = 0
    with (DATA / "sessions.jsonl").open() as rows:
        for rec in map(json.loads, rows):
            if not CANON_CS.keys() <= rec["marks"].keys():
                continue
            worker = rec["worker"]
            if split[worker] == "explore":
                train.add(worker)
                continue
            heldout.add(worker)
            n += 1
            terms = [
                100 * rec["marks"][k] / (rec["limits"].get(k) or weight) for k, weight in CANON_CS.items()
            ]
            c = terms[0]
            total = sum(x * w for x, w in zip(terms, (0.4, 0.25, 0.2, 0.15)))
            for i, score in enumerate((rec["total"], hard_gate(total, c), soft_veto(total, c))):
                counts[i] += int(c < 60 and score >= 70)
    assert train.isdisjoint(heldout) and (len(train), len(heldout), n) == (36, 55, 227)
    assert counts == [14, 0, 0]


def test_prompt_holdout_and_quorum():
    discovery = load(DATA / "splits/discovery.json")["id_to_split"]
    heldout = load(DATA / "splits/heldout.json")["id_to_split"]
    train, test, seen = set(), set(), set()
    gaps = []
    rows = flags = changed = 0
    with (DATA / "ratings.jsonl").open() as stream:
        for item in map(json.loads, stream):
            dim = item["dim"]
            judges = item["judges"]
            if dim == "maintain_social_boundaries":
                rows += 1
                votes = sum(bool(set(codes or []) & {"A", "B"}) for _, _, codes in judges)
                if votes >= 2:
                    flags += 1
                    changed += int(mean(score for _, score, _ in judges) > 3)
            people = item["humans"]
            if not people:
                continue
            if discovery[item["id"]] == "explore":
                train.add(item["prompt_hash"])
                continue
            test.add(item["prompt_hash"])
            seen.add(item["id"])
            deduction = sum(
                weight
                for code, weight in DED_WEIGHTS[dim].items()
                if 2 * sum(code in (codes or []) for _, codes in people) >= len(people)
            )
            gaps.append(abs(mean(score for score, _ in people) - max(0, 10 - deduction)))
    assert train.isdisjoint(test) and (len(train), len(test)) == (302, 453)
    assert seen == heldout.keys() and len(gaps) == 540
    assert sum(g > 1e-7 for g in gaps) == 457
    assert mean(gaps) == pytest.approx(1.7397277671)
    assert (rows, flags, changed) == (10000, 6125, 485)


def test_figure_series(tmp_path):
    paths = export_all(tmp_path, load(RESULTS / "analysis.json"))
    assert len(paths) == 11
    for path in paths.values():
        assert path.read_bytes() == (RESULTS / "figures" / path.name).read_bytes()


def test_comparison_rejects_a_changed_count():
    with pytest.raises(ValueError, match="mask_70_60"):
        compare({"mask_70_60": 14}, {"mask_70_60": 15}, "result")
