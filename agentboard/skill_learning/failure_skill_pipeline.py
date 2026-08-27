import json
from typing import TypedDict

from agentboard.skill_learning.failure_reflector import (
    reflect_failure,
    reflection_to_micro_skill_candidate,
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


class GroundedFailureSkillResult(TypedDict):
    candidate: dict
    reflection: dict
    initial_consistency: dict
    initial_grounding: dict
    final_consistency: dict
    final_grounding: dict
    repaired: bool
    repair_attempts: int


def _build_validation_feedback(
    candidate: dict,
    consistency_report: dict,
    grounding_report: dict,
) -> str:
    return f"""
The candidate skill failed automatic validation.

Candidate:
{json.dumps(candidate, indent=2)}

State-consistency report:
{json.dumps(consistency_report, indent=2)}

Action-grounding report:
{json.dumps(grounding_report, indent=2)}

Repair the instruction so that BOTH conditions hold:

1. Its first executable action must be valid from the CURRENT
   structured state.

2. The instruction must not contain unsupported pseudo-actions.

Important:
- Preserve the skill name.
- Preserve the structured state requirements.
- Structured state is the source of truth.
- Do NOT use "search", "find", "look for", or "inspect"
  as executable actions.
- Use grounded ALFWorld actions such as:
  "go to <receptacle>",
  "open <container>",
  "take <target> from <receptacle>",
  "put <target> in/on <destination>",
  or "clean <target> with <sinkbasin>".
- Make the smallest repair necessary.
""".strip()


def _validate_candidate(candidate: dict):
    consistency = check_instruction_state_consistency(
        candidate
    )

    grounding = check_instruction_grounding(
        candidate.get("instruction", "")
    )

    return consistency, grounding


def build_grounded_failure_candidate(
    item: dict,
    library: dict,
    model: str = "gpt-4o-mini",
    max_repair_attempts: int = 2,
) -> GroundedFailureSkillResult:
    """
    End-to-end failed-trajectory skill pipeline:

    failed trajectory
        -> failure reflection
        -> trajectory-grounded structured state
        -> canonical condition
        -> state/action validation
        -> bounded repair when needed
        -> final validated candidate
    """

    reflection = reflect_failure(
        item,
        library,
        model=model,
    )

    candidate = reflection_to_micro_skill_candidate(
        reflection,
        item["task_family"],
    )

    (
        initial_consistency,
        initial_grounding,
    ) = _validate_candidate(candidate)

    current_candidate = candidate
    current_consistency = initial_consistency
    current_grounding = initial_grounding

    repair_attempts = 0

    while (
        (
            not current_consistency["consistent"]
            or not current_grounding["grounded"]
        )
        and repair_attempts < max_repair_attempts
    ):
        feedback = _build_validation_feedback(
            current_candidate,
            current_consistency,
            current_grounding,
        )

        repaired = repair_rejected_skill(
            current_candidate,
            feedback,
            model=model,
        )

        # Trajectory-grounded structured state is authoritative.
        repaired["state_requirements"] = dict(
            candidate["state_requirements"]
        )

        repaired["condition"] = render_state_condition(
            repaired["state_requirements"]
        )

        current_candidate = {
            "name": repaired["name"],
            "task_family": item["task_family"],
            "condition": repaired["condition"],
            "state_requirements":
                repaired["state_requirements"],
            "instruction": repaired["instruction"],
            "failure_notes":
                repaired["failure_notes"],
        }

        (
            current_consistency,
            current_grounding,
        ) = _validate_candidate(
            current_candidate
        )

        repair_attempts += 1

    if not current_consistency["consistent"]:
        raise ValueError(
            "Candidate remained state-inconsistent "
            "after bounded repair."
        )

    if not current_grounding["grounded"]:
        raise ValueError(
            "Candidate remained action-ungrounded "
            "after bounded repair."
        )

    return {
        "candidate": current_candidate,
        "reflection": reflection,
        "initial_consistency":
            initial_consistency,
        "initial_grounding":
            initial_grounding,
        "final_consistency":
            current_consistency,
        "final_grounding":
            current_grounding,
        "repaired": repair_attempts > 0,
        "repair_attempts": repair_attempts,
    }
