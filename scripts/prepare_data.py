"""Build the score tables from local copies of the two benchmark releases."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRITERIA = ("Correctness & Accuracy", "Task Requirements", "Deliverable Completeness", "Technical Quality")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_records(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def group_labels(values, prefix):
    """Keep group order stable for the seeded resampling draws."""
    return {value: f"{prefix}{i:03d}" for i, value in enumerate(sorted(set(values)), 1)}


def session_rows(root):
    folder = root / "leaderboard_data"
    sessions = load(folder / "sessions.json")
    tasks = {t["task_id"]: t for t in load(folder / "tasks.json")}
    scores = {s["_id"]: s for s in load(folder / "scores.json")}
    workers = group_labels((r["user_id"] for r in sessions), "w")
    task_codes = group_labels((r["task_id"] for r in sessions), "t")
    for row in sessions:
        session = row["session_id"]
        task = tasks.get(row["task_id"], {})
        score = scores.get(row.get("autograde_score_id")) or {}
        limits = {
            x["name"]: x["max_score"]
            for x in task.get("rubric", {}).get("criteria", [])
            if x.get("name") in CRITERIA
        }
        marks = {
            x["criterion_name"]: x["score"]
            for x in score.get("detailed_scores", [])
            if x.get("criterion_name") in CRITERIA and x.get("score") is not None
        }
        path = root / "interaction_logs" / session / "extracted_log.jsonl"
        lines = [
            line for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()
        ]
        missing = not lines or (len(lines) == 1 and "no_extracted_log_reason" in lines[0])
        yield dict(
            session=session[:8],
            worker=workers[row["user_id"]],
            task=task_codes[row["task_id"]],
            dataset=task.get("dataset", "unknown"),
            agent=row["agent_id"],
            log_missing=missing,
            total=score.get("overall_score"),
            marks=marks,
            limits=limits,
        )


def annotation_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            digest = hashlib.sha256(str(row.get("prompt", "")).encode()).hexdigest()[:16]
            judges = [
                [a["evaluator"], a.get("score"), a.get("evaluator_deductions")]
                for a in row.get("model_annotations") or []
            ]
            humans = [
                [a.get("score"), a.get("evaluator_deductions")] for a in row.get("human_annotations") or []
            ]
            yield dict(
                id=row["id"],
                dim=row["dim"],
                prompt_hash=digest,
                subject_model=row["subject_model"],
                judges=judges,
                humans=humans,
            )


def verify_sources(folder):
    for name, digest in load(ROOT / "configs" / "sources.json")["files"].items():
        with (folder / name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError(f"Source checksum differs for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, help="Folder containing collabskill and humanagencybench")
    parser.add_argument("output", type=Path, help="New folder for the two derived tables")
    args = parser.parse_args()
    verify_sources(args.sources)
    args.output.mkdir(parents=True, exist_ok=False)
    write_records(args.output / "sessions.jsonl", session_rows(args.sources / "collabskill"))
    write_records(
        args.output / "ratings.jsonl",
        annotation_rows(args.sources / "humanagencybench" / "annotations.jsonl"),
    )
    for name in ("sessions.jsonl", "ratings.jsonl"):
        with (args.output / name).open("rb") as source:
            print(hashlib.file_digest(source, "sha256").hexdigest(), name)


if __name__ == "__main__":
    main()
