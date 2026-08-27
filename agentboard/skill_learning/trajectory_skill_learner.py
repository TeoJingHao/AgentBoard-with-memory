from typing import Optional, TypedDict

from agentboard.skill_learning.failure_skill_pipeline import (
    build_grounded_failure_candidate,
)
from agentboard.skill_learning.micro_skill_extractor import (
    extract_micro_skill,
    decide_skill_update,
    resolve_modified_skill,
    build_added_library_candidate,
    build_modified_library_candidate,
    save_library_candidate,
)

from agentboard.skill_learning.instruction_consistency import (
    check_instruction_state_consistency,
)
from agentboard.skill_learning.instruction_grounding import (
    check_instruction_grounding,
)
from agentboard.skill_learning.skill_repair import (
    repair_rejected_skill,
)
from agentboard.skill_learning.skill_state import (
    render_state_condition,
)


class TrajectorySkillLearningResult(TypedDict, total=False):
    source: str
    candidate: Optional[dict]
    extraction: dict
    failure_pipeline: dict
    update_decision: Optional[dict]
    candidate_library: Optional[dict]
    candidate_library_path: Optional[str]
    changed: bool


def _validate_skill(candidate: dict):
    consistency = check_instruction_state_consistency(
        candidate
    )

    grounding = check_instruction_grounding(
        candidate.get("instruction", "")
    )

    return consistency, grounding


def _repair_resolved_modified_skill(
    resolved: dict,
    model: str,
    max_attempts: int = 2,
) -> dict:
    """
    Validate an LLM-merged MODIFY result and repair only its
    instruction when necessary.

    The resolved structured state is preserved during repair.
    """
    state_requirements = dict(
        resolved.get("state_requirements", {})
    )

    candidate = {
        "name": resolved["name"],
        "condition": render_state_condition(
            state_requirements
        ),
        "state_requirements": state_requirements,
        "instruction": resolved["instruction"],
        "failure_notes": resolved["failure_notes"],
    }

    consistency, grounding = _validate_skill(
        candidate
    )

    attempts = 0

    while (
        (
            not consistency["consistent"]
            or not grounding["grounded"]
        )
        and attempts < max_attempts
    ):
        feedback = (
            "The merged skill failed automatic validation.\n\n"
            f"State consistency:\n{consistency}\n\n"
            f"Action grounding:\n{grounding}\n\n"
            "Repair the instruction so that its first executable "
            "action is valid from the structured state. "
            "Do not use unsupported pseudo-actions such as "
            "'search', 'find', 'look for', or 'inspect'. "
            "Preserve the skill name and structured state."
        )

        repaired = repair_rejected_skill(
            candidate,
            feedback,
            model=model,
        )

        # Resolved structured state remains authoritative during
        # instruction repair.
        candidate["instruction"] = repaired[
            "instruction"
        ]

        candidate["failure_notes"] = repaired[
            "failure_notes"
        ]

        candidate["state_requirements"] = dict(
            state_requirements
        )

        candidate["condition"] = (
            render_state_condition(
                state_requirements
            )
        )

        consistency, grounding = _validate_skill(
            candidate
        )

        attempts += 1

    if not consistency["consistent"]:
        raise ValueError(
            "Resolved MODIFY skill remained "
            "state-inconsistent after bounded repair."
        )

    if not grounding["grounded"]:
        raise ValueError(
            "Resolved MODIFY skill remained "
            "action-ungrounded after bounded repair."
        )

    return {
        "name": resolved["name"],
        "when": candidate["condition"],
        "state_requirements":
            candidate["state_requirements"],
        "instruction": candidate["instruction"],
        "failure_notes":
            candidate["failure_notes"],
    }


def _require_success_flag(item: dict) -> bool:
    """
    Require an explicit trajectory-level success label.

    We deliberately do not infer success from partial progress because
    successful extraction and failed-trajectory reflection use different
    grounding logic.
    """
    if "success" not in item:
        raise ValueError(
            "Trajectory item is missing explicit 'success' field."
        )

    return bool(item["success"])


def learn_skill_from_trajectory(
    item: dict,
    library: dict,
    model: str = "gpt-4o-mini",
    output_path: Optional[str] = None,
) -> TrajectorySkillLearningResult:
    """
    Unified trajectory-to-library-candidate controller.

    Successful trajectory:
        trajectory-grounded skill extraction

    Failed trajectory:
        grounded failure reflection
        -> state/action validation
        -> bounded repair

    Candidate:
        -> ADD / MODIFY / KEEP decision
        -> candidate library if the active library should change

    The active library is NEVER modified in place.
    """

    succeeded = _require_success_flag(item)

    extraction = None
    failure_pipeline = None

    if succeeded:
        source = "successful_trajectory"

        extraction = extract_micro_skill(
            item,
            model=model,
        )

        if extraction["status"] == "skip":
            return {
                "source": source,
                "candidate": None,
                "extraction": extraction,
                "failure_pipeline": {},
                "update_decision": None,
                "candidate_library": None,
                "candidate_library_path": None,
                "changed": False,
            }

        candidate = extraction

    else:
        source = "failed_trajectory"

        failure_pipeline = build_grounded_failure_candidate(
            item,
            library,
            model=model,
        )

        candidate = failure_pipeline["candidate"]

    decision = decide_skill_update(
        candidate,
        library,
        model=model,
    )

    operation = decision["operation"]

    if operation == "keep":
        return {
            "source": source,
            "candidate": candidate,
            "extraction": extraction or {},
            "failure_pipeline": failure_pipeline or {},
            "update_decision": decision,
            "candidate_library": None,
            "candidate_library_path": None,
            "changed": False,
        }

    if operation == "add":
        candidate_library = build_added_library_candidate(
            library,
            candidate,
        )

    elif operation == "modify":
        target_skill = decision.get("target_skill")

        if not target_skill:
            raise ValueError(
                "MODIFY decision requires target_skill."
            )

        micro_skills = library.get(
            "micro_skills",
            {},
        )

        if target_skill not in micro_skills:
            raise ValueError(
                f"MODIFY target skill does not exist: "
                f"{target_skill}"
            )

        resolved = resolve_modified_skill(
            target_skill_name=target_skill,
            existing_skill=micro_skills[target_skill],
            candidate=candidate,
            model=model,
        )

        resolved = _repair_resolved_modified_skill(
            resolved,
            model=model,
        )

        candidate_library = build_modified_library_candidate(
            library,
            resolved,
        )

    else:
        raise ValueError(
            f"Unexpected update operation: {operation}"
        )

    candidate_library_path = None

    if output_path is not None:
        candidate_library_path = save_library_candidate(
            candidate_library,
            output_path=output_path,
        )

    return {
        "source": source,
        "candidate": candidate,
        "extraction": extraction or {},
        "failure_pipeline": failure_pipeline or {},
        "update_decision": decision,
        "candidate_library": candidate_library,
        "candidate_library_path": candidate_library_path,
        "changed": True,
    }
