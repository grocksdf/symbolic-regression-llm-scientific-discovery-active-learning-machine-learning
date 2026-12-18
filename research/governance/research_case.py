"""Check a research handoff. Execution and data permissions stay with the original contract."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

STAGES = (
    "question", "prior_art", "hypothesis", "implementation",
    "contract", "execution_audit", "promotion_review", "delivery",
)
OWNERS = dict(zip(STAGES, (
    "scientist", "literature_reviewer", "scientist", "engineer",
    "experiment_lead", "experiment_lead", "independent_reviewer", "coordinator",
)))
STATES = {"EXPERIMENTAL", "BLOCKED", "FAILED", "ARCHIVED", "APPROVED"}
OUTCOMES = {"APPROVED", "BLOCKED", "FAILED"}
EXECUTION = {"NOT_RUN", "RUNNING", "HOLD", "COMPLETE", "COMPLETE_WITH_FAILURES"}
EVIDENCE = {"CORRECTNESS", "DEVELOPMENT", "INDEPENDENT_CONFIRMATION"}
CASE_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_new(path, data):
    encoded = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded)


def create(case_id, question):
    require(CASE_ID.fullmatch(case_id), "invalid case ID")
    require(question.strip(), "question is required")
    return dict(schema=1, id=case_id, question=question, status="EXPERIMENTAL",
                execution_status="NOT_RUN", evidence_level=None,
                data_boundary=None, next_action="核对问题和已有证据", stages={})


def check_artifacts(entries, root, stage):
    require(isinstance(entries, list) and entries, f"{stage}: evidence required")
    checked = set()
    for entry in entries:
        relative = Path(entry["path"])
        require(not relative.is_absolute() and not relative.drive and ".." not in relative.parts,
                f"{stage}: artifact must use a workspace-relative path")
        path = (root / relative).resolve()
        require(path.is_relative_to(root) and path.is_file(), f"{stage}: invalid artifact {relative}")
        require(digest(path) == entry["sha256"], f"{stage}: hash mismatch {relative}")
        checked.add(entry["sha256"])
    return checked


def artifact(path, root):
    path = path.resolve()
    require(path.is_relative_to(root) and path.is_file(), "artifact must be a file under the workspace")
    return dict(path=path.relative_to(root).as_posix(), sha256=digest(path))


def validate(case, root):
    require(case["schema"] == 1 and CASE_ID.fullmatch(case["id"]), "invalid case schema or ID")
    require(case["question"].strip(), "question is required")
    require(case["status"] in STATES, "invalid research status")
    require(case["execution_status"] in EXECUTION, "invalid execution status")
    require(case["evidence_level"] in EVIDENCE | {None}, "invalid evidence level")
    require(case["next_action"].strip(), "next action or closeout reason is required")
    stages = case["stages"]
    require(not set(stages) - set(STAGES), "unknown stage")
    early = STAGES[:6]
    portfolio = [key for key in early if key in stages]
    require(portfolio == list(early[:len(portfolio)]), "incomplete or unordered evidence chain")
    hashes = {}
    actor_ids = {}
    for name, entry in stages.items():
        require(entry["role"] == OWNERS[name], f"{name}: unexpected owner role")
        actor = entry["actor"].strip()
        require(actor and entry["finding"].strip(), f"{name}: actor and finding required")
        actor_ids[name] = actor.casefold()
        hashes[name] = check_artifacts(entry["artifacts"], root, name)

    if "contract" in stages:
        require(isinstance(case["data_boundary"], str) and case["data_boundary"].strip(),
                "contract requires a recorded data boundary")
    if case["execution_status"] != "NOT_RUN":
        require("contract" in stages, "execution status requires the frozen contract")
    if "execution_audit" in stages:
        require(case["execution_status"] in {"HOLD","COMPLETE","COMPLETE_WITH_FAILURES"},
                "execution audit requires an execution terminal")
    review = stages.get("promotion_review")
    if review is not None:
        # A project may reject a proposal before implementation or execution.
        require("question" in stages, "promotion review requires a recorded question")
        require(review["outcome"] in OUTCOMES, "invalid independent review outcome")
        conflicted = {actor_ids[k] for k in ("question", "hypothesis", "implementation",
                                            "contract", "execution_audit") if k in actor_ids}
        require(actor_ids["promotion_review"] not in conflicted,
                "independent reviewer also proposed, implemented or ran the work")
        reviewed = set(review["reviewed_sha256"])
        require(hashes["question"] <= reviewed, "review must bind the recorded question")
        if "execution_audit" in stages:
            require(hashes["contract"] | hashes["execution_audit"] <= reviewed,
                    "review must bind current contract and execution evidence")
        if review["outcome"] == "APPROVED":
            require("execution_audit" in stages, "approval requires audited execution")
            require(case["execution_status"] in {"COMPLETE","COMPLETE_WITH_FAILURES"},
                    "approval requires completed execution")
            require(case["evidence_level"] in {"DEVELOPMENT","INDEPENDENT_CONFIRMATION"},
                    "correctness checks alone cannot approve a research promotion")
        require(case["status"] in {review["outcome"], "ARCHIVED"},
                "case status must match the review disposition")
    if case["status"] in {"APPROVED", "FAILED", "ARCHIVED"}:
        require(review is not None, "closing a case requires an independent review")
    if "delivery" in stages:
        require(review is not None, "delivery requires a recorded review disposition")
    next_stage = (next((key for key in early if key not in stages), "promotion_review")
                  if review is None else ("delivery" if "delivery" not in stages else None))
    return dict(id=case["id"], status=case["status"], execution_status=case["execution_status"],
                evidence_level=case["evidence_level"], next_stage=next_stage,
                next_action=case["next_action"], verified_stages=list(stages))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    new = commands.add_parser("new")
    new.add_argument("case", type=Path)
    new.add_argument("--id", required=True)
    new.add_argument("--question", required=True)
    for name, argument in (("check", "case"), ("artifact", "path")):
        sub = commands.add_parser(name)
        sub.add_argument(argument, type=Path)
        sub.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "new":
            write_new(args.case, create(args.id, args.question))
            return 0
        root = args.root.resolve(strict=True)
        result = (validate(read(args.case), root) if args.command == "check"
                  else artifact(args.path, root))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, TypeError, KeyError, AttributeError) as exc:
        print(f"Research record invalid: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
