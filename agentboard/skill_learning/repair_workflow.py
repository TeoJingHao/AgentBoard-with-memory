from typing import TypedDict
import json

from agentboard.skill_learning.skill_repair import (
    RepairedMicroSkill,
    repair_rejected_skill,
)
from agentboard.skill_learning.micro_skill_extractor import (
    build_added_library_candidate,
    build_modified_library_candidate,
    save_library_candidate,
)
from agentboard.skill_learning.validation_gate import should_accept_candidate


class RepairPreparationResult(TypedDict):
    repaired_skill: RepairedMicroSkill
    candidate_library_path: str


class RepairValidationResult(TypedDict):
    accepted: bool
    decision: str
    active_metrics: dict
    repaired_metrics: dict


def prepare_repaired_candidate(
    active_library: dict,
    rejected_skill: dict,
    validation_feedback: str,
    output_path: str,
    model: str = "gpt-4o-mini",
) -> RepairPreparationResult:
    """
    Repair a rejected skill using validation feedback and build
    a new candidate skill library without modifying the active library.
    """

    repaired_skill = repair_rejected_skill(
        candidate=rejected_skill,
        validation_feedback=validation_feedback,
        model=model,
    )

    skill_name = repaired_skill["name"]
    active_micro_skills = active_library.get("micro_skills", {})

    if skill_name in active_micro_skills:
        resolved_skill = {
            "name": skill_name,
            "when": repaired_skill["condition"],
            "instruction": repaired_skill["instruction"],
            "failure_notes": repaired_skill["failure_notes"],
            "state_requirements": repaired_skill["state_requirements"],
        }

        candidate_library = build_modified_library_candidate(
            active_library,
            resolved_skill,
        )
    else:
        candidate_library = build_added_library_candidate(
            active_library,
            repaired_skill,
        )

    saved_path = save_library_candidate(
        candidate_library,
        output_path,
    )

    return {
        "repaired_skill": repaired_skill,
        "candidate_library_path": saved_path,
    }


def finalize_repair_validation(
    active_metrics: dict,
    repaired_metrics: dict,
) -> RepairValidationResult:
    """
    Apply the validation gate after evaluating the repaired candidate.
    """

    accepted = should_accept_candidate(
        active_metrics,
        repaired_metrics,
    )

    return {
        "accepted": accepted,
        "decision": "ACCEPT" if accepted else "REJECT",
        "active_metrics": active_metrics,
        "repaired_metrics": repaired_metrics,
    }


def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)
