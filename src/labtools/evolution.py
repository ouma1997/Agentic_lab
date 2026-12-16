"""Skill evolution: the agent proposes changes to the lab's skills, a researcher decides.

    propose_skill_update  (agent)   writes a reviewable proposal: rationale, evidence, diff
    list_skill_proposals  (anyone)  pending and decided proposals
    review_skill_proposal (human)   approve -> the skill file is updated and the decision logged;
                                    reject  -> only the decision is logged

Skills are never edited by the agent directly. The approval step is plain Python so any front
end (the desk UI through MCP, a CLI, a script) can drive it:

    python -m labtools proposals list
    python -m labtools proposals review <proposal_id> approve --note "checked against S2-0426"
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
from datetime import datetime
from pathlib import Path

from utils.session_artifacts import data_root, repo_root


def skills_root() -> Path:
    configured = os.getenv("AGENTIC_LAB_SKILLS_ROOT")
    return Path(configured).expanduser().resolve() if configured else repo_root() / "skills"


def proposals_root() -> Path:
    return data_root() / "output" / "skill_proposals"


def _skill_file(skill: str) -> Path | None:
    """Find skills/<group>/<skill>/SKILL.md (group: topics or projects) by the skill's name."""
    matches = list(skills_root().glob(f"*/{skill}/SKILL.md"))
    return matches[0] if len(matches) == 1 else None


def _load(proposal_id: str) -> tuple[Path, dict] | None:
    path = proposals_root() / f"{Path(proposal_id).stem}.json"
    return (path, json.loads(path.read_text())) if path.is_file() else None


def propose_skill_update(skill_name: str, rationale: str, evidence: list[str],
                         old_text: str, new_text: str) -> str:
    """Propose a change to a skill for a researcher to review. It never edits the skill.

    Args:
        skill_name: the skill's name (its directory name).
        rationale: why the change is needed, in two to four sentences.
        evidence: what supports it: session ids, file paths, figures, PMIDs.
        old_text: the exact passage of SKILL.md to replace; empty to append at the end.
        new_text: the full revised passage.
    """
    skill = _skill_file(skill_name)
    if skill is None:
        return f"Error: no unique skill named {skill_name!r}."
    if not evidence:
        return "Error: a proposal needs evidence."
    current = skill.read_text(encoding="utf-8")
    if old_text and current.count(old_text) != 1:
        return "Error: old_text must occur exactly once in the skill. Copy it verbatim."
    proposed = (current.replace(old_text, new_text) if old_text
                else current.rstrip("\n") + "\n\n" + new_text.strip() + "\n")
    rel = skill.relative_to(skills_root()).as_posix()
    diff = "".join(difflib.unified_diff(current.splitlines(True), proposed.splitlines(True),
                                        f"a/skills/{rel}", f"b/skills/{rel}"))
    if not diff:
        return "Error: the proposal does not change the skill."
    proposal_id = f"{skill_name}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    record = {"id": proposal_id, "skill": skill_name, "skill_file": rel, "status": "pending",
              "created": datetime.now().isoformat(timespec="seconds"), "rationale": rationale,
              "evidence": list(evidence), "diff": diff, "base_text": current, "proposed_text": proposed}
    root = proposals_root()
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{proposal_id}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    lines = diff.splitlines()
    added = sum(line.startswith("+") and not line.startswith("+++") for line in lines)
    removed = sum(line.startswith("-") and not line.startswith("---") for line in lines)
    return (f"Proposal {proposal_id} written (+{added}/-{removed} lines), pending review. "
            "A researcher approves or rejects it in the desk UI.")


def list_skill_proposals(status: str = "pending") -> str:
    """List skill-update proposals with their rationale and diff.

    Args:
        status: pending, approved, rejected or all.
    """
    root = proposals_root()
    records = [json.loads(p.read_text()) for p in sorted(root.glob("*.json"))] if root.is_dir() else []
    records = [r for r in records if status == "all" or r["status"] == status]
    if not records:
        return f"No {status} proposals."
    return "\n\n".join(
        f"## {r['id']} [{r['status']}]\nSkill: {r['skill']}\nRationale: {r['rationale']}\n"
        f"Evidence: {'; '.join(r['evidence'])}\n```diff\n{r['diff']}```" for r in records)


def review_skill_proposal(proposal_id: str, decision: str, note: str = "", reviewer: str = "researcher") -> str:
    """Approve or reject a skill-update proposal. This is the researcher's decision.

    Args:
        proposal_id: the id shown by list_skill_proposals.
        decision: approve or reject.
        note: the reviewer's reason or conditions.
        reviewer: who decided.
    """
    loaded = _load(proposal_id)
    if loaded is None:
        return f"Error: no proposal {proposal_id}."
    path, record = loaded
    if record["status"] != "pending":
        return f"Error: proposal {proposal_id} is already {record['status']}."
    if decision not in ("approve", "reject"):
        return "Error: decision must be approve or reject."
    if decision == "approve":
        skill = skills_root() / record["skill_file"]
        if skill.read_text(encoding="utf-8") != record["base_text"]:
            return "Error: the skill changed since this proposal was made; ask for a new proposal."
        skill.write_text(record["proposed_text"], encoding="utf-8")
    record.update(status="approved" if decision == "approve" else "rejected", reviewer=reviewer,
                  note=note, decided=datetime.now().isoformat(timespec="seconds"))
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    with (skills_root() / "EVOLUTION_LOG.md").open("a", encoding="utf-8") as log:
        log.write(f"\n## {record['decided']} | {record['skill']} | {record['status']} by {reviewer}\n\n"
                  f"- Proposal: {record['id']}\n- Rationale: {record['rationale']}\n"
                  f"- Evidence: {'; '.join(record['evidence'])}\n" + (f"- Note: {note}\n" if note else ""))
    return f"Proposal {proposal_id} {record['status']}." + (
        f" Updated skills/{record['skill_file']}." if decision == "approve" else "")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m labtools proposals")
    sub = parser.add_subparsers(dest="command", required=True)
    show = sub.add_parser("list")
    show.add_argument("--status", default="pending")
    review = sub.add_parser("review")
    review.add_argument("proposal_id")
    review.add_argument("decision", choices=["approve", "reject"])
    review.add_argument("--note", default="")
    review.add_argument("--reviewer", default=os.getenv("USER", "researcher"))
    args = parser.parse_args(argv)
    if args.command == "list":
        print(list_skill_proposals(args.status))
    else:
        print(review_skill_proposal(args.proposal_id, args.decision, args.note, args.reviewer))


if __name__ == "__main__":
    main()
