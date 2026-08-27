import re
from typing import Dict, Optional


ACTION_VERBS = (
    "go",
    "take",
    "put",
    "open",
    "close",
    "clean",
    "cool",
    "heat",
    "toggle",
)


def infer_first_action_verb(
    instruction: str,
) -> Optional[str]:
    """
    Infer the first ALFWorld-style executable action mentioned
    by a skill instruction.
    """
    instruction_lower = instruction.lower()

    matches = []

    for verb in ACTION_VERBS:
        match = re.search(
            rf"\b{verb}\b",
            instruction_lower,
        )

        if match:
            matches.append(
                (match.start(), verb)
            )

    if not matches:
        return None

    matches.sort()

    return matches[0][1]


def infer_initial_action_requirements(
    instruction: str,
) -> Dict[str, bool]:
    """
    Infer only high-confidence state requirements for the FIRST
    executable action described by the instruction.
    """
    verb = infer_first_action_verb(
        instruction
    )

    if verb is None:
        return {}

    if verb == "take":
        return {
            "target_in_inventory": False,
            "target_visible": True,
        }

    if verb == "put":
        return {
            "target_in_inventory": True,
        }

    if verb == "clean":
        return {
            "target_in_inventory": True,
            "at_sinkbasin": True,
        }

    if verb == "open":
        return {
            "current_container_closed": True,
        }

    # "go to ..." changes state rather than requiring one of
    # our currently tracked target-state predicates.
    return {}


def check_instruction_state_consistency(
    skill: dict,
) -> dict:
    """
    Check whether the skill's current structured state contradicts
    the preconditions of its first executable instruction.

    Missing requirements are reported separately from direct conflicts.
    """
    structured = skill.get(
        "state_requirements",
        {},
    )

    instruction_requirements = (
        infer_initial_action_requirements(
            skill.get("instruction", "")
        )
    )

    conflicts = {}
    missing = {}

    for state_name, required_value in (
        instruction_requirements.items()
    ):
        if state_name not in structured:
            missing[state_name] = (
                required_value
            )
            continue

        structured_value = structured[
            state_name
        ]

        if structured_value != required_value:
            conflicts[state_name] = {
                "structured_state":
                    structured_value,
                "instruction_requires":
                    required_value,
            }

    return {
        "consistent": len(conflicts) == 0,
        "first_action_verb":
            infer_first_action_verb(
                skill.get("instruction", "")
            ),
        "instruction_requirements":
            instruction_requirements,
        "conflicts": conflicts,
        "missing_requirements": missing,
    }
