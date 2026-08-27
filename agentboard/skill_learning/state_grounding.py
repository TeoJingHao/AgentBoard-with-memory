import re
from typing import Dict, Optional

from agentboard.skill_learning.skill_state import (
    render_state_condition,
)

from agentboard.skill_learning.trajectory_state import (
    reconstruct_pre_action_states,
)


ACTION_VERBS = (
    "take",
    "put",
    "open",
    "close",
    "toggle",
    "clean",
    "cool",
    "heat",
    "go",
)


SUCCESS_MARKERS = {
    "take": "you pick up",
    "put": "you put",
    "open": "you open",
    "close": "you close",
    "toggle": "you toggle",
    "clean": "you clean",
    "cool": "you cool",
    "heat": "you heat",
}


def infer_skill_action_verb(skill: dict) -> Optional[str]:
    """
    Infer the main ALFWorld action verb described by a skill instruction.
    """
    instruction = skill.get("instruction", "").lower()

    for verb in ACTION_VERBS:
        if re.search(rf"\b{verb}\b", instruction):
            return verb

    return None


def is_positive_action_evidence(
    action: str,
    observation: str,
    progress_before: float,
    progress_after: float,
) -> bool:
    """
    Decide whether a trajectory step provides positive evidence that
    the action pattern worked.
    """
    action_lower = action.lower().strip()
    obs_lower = (observation or "").lower()

    if action_lower == "check valid actions":
        return False

    if "nothing happens" in obs_lower:
        return False

    verb = action_lower.split()[0] if action_lower else ""

    marker = SUCCESS_MARKERS.get(verb)

    if marker and marker in obs_lower:
        return True

    if progress_after > progress_before:
        return True

    return False


def find_supporting_action_state(
    item: dict,
    skill: dict,
) -> Optional[dict]:
    """
    Find the strongest positive trajectory step supporting the
    skill's main action, and return the state immediately before it.
    """
    verb = infer_skill_action_verb(skill)

    if verb is None:
        return None

    states = reconstruct_pre_action_states(item)

    best = None
    previous_progress = 0.0

    for step, state_record in zip(item["trajectory"], states):
        action = step["action"].strip()
        action_lower = action.lower()

        progress_after = float(step["progress_rate"])
        progress_before = previous_progress

        previous_progress = progress_after

        if not action_lower.startswith(verb + " "):
            continue

        if not is_positive_action_evidence(
            action=action,
            observation=step["observation"],
            progress_before=progress_before,
            progress_after=progress_after,
        ):
            continue

        progress_gain = progress_after - progress_before

        candidate = {
            "step": step["step"],
            "action": action,
            "observation": step["observation"],
            "progress_gain": progress_gain,
            "state": state_record["state"],
            "current_location": state_record["current_location"],
            "held_target": state_record["held_target"],
        }

        if best is None or candidate["progress_gain"] > best["progress_gain"]:
            best = candidate

    return best


def build_state_grounding_report(
    item: dict,
    skill: dict,
) -> dict:
    """
    Compare LLM-proposed state requirements against trajectory evidence.
    """
    support = find_supporting_action_state(
        item,
        skill,
    )

    if support is None:
        return {
            "grounded": False,
            "reason": "No positive supporting action was found.",
            "support": None,
            "mismatches": {},
        }

    requirements = skill.get(
        "state_requirements",
        {},
    )

    observed_state: Dict[str, bool] = support["state"]

    mismatches = {}

    for state_name, expected_value in requirements.items():
        if state_name not in observed_state:
            mismatches[state_name] = {
                "expected": expected_value,
                "observed": None,
            }
            continue

        observed_value = observed_state[state_name]

        if observed_value != expected_value:
            mismatches[state_name] = {
                "expected": expected_value,
                "observed": observed_value,
            }

    return {
        "grounded": len(mismatches) == 0,
        "reason": (
            "All proposed requirements match trajectory evidence."
            if not mismatches
            else "Some proposed requirements contradict trajectory evidence."
        ),
        "support": support,
        "mismatches": mismatches,
    }


def infer_action_semantic_requirements(
    support: dict,
) -> Dict[str, bool]:
    """
    Infer only high-confidence state preconditions from the
    positively supported ALFWorld action.

    Keep this deliberately conservative to avoid treating every
    observed state value as a necessary skill precondition.
    """
    action = support["action"].lower().strip()

    if not action:
        return {}

    verb = action.split()[0]
    requirements: Dict[str, bool] = {}

    if verb == "take":
        requirements["target_in_inventory"] = False
        requirements["target_visible"] = True

    elif verb == "clean":
        requirements["target_in_inventory"] = True

        current_location = support.get("current_location")

        if (
            current_location is not None
            and current_location.startswith("sinkbasin ")
        ):
            requirements["at_sinkbasin"] = True

    elif verb == "open":
        requirements["current_container_closed"] = True

    return requirements


def reconcile_state_requirements(
    item: dict,
    skill: dict,
) -> dict:
    """
    Ground a skill's proposed structured requirements against
    trajectory evidence.

    Policy:
    1. Keep proposed requirements that agree with positive evidence.
    2. Remove proposed requirements contradicted by positive evidence.
    3. Add only high-confidence action-semantic requirements.
    4. Do NOT copy the entire observed state into the skill.
    """
    report = build_state_grounding_report(
        item,
        skill,
    )

    if report["support"] is None:
        return {
            "skill": skill,
            "report": report,
            "changed": False,
        }

    support = report["support"]
    observed_state = support["state"]

    proposed = skill.get(
        "state_requirements",
        {},
    )

    reconciled = {}

    # Preserve only proposed requirements supported by evidence.
    for state_name, expected_value in proposed.items():
        if (
            state_name in observed_state
            and observed_state[state_name] == expected_value
        ):
            reconciled[state_name] = expected_value

    # Add conservative action-semantic requirements.
    semantic_requirements = infer_action_semantic_requirements(
        support
    )

    reconciled.update(
        semantic_requirements
    )

    grounded_skill = dict(skill)
    grounded_skill["state_requirements"] = reconciled
    grounded_skill["condition"] = render_state_condition(
        reconciled
    )

    return {
        "skill": grounded_skill,
        "report": report,
        "changed": reconciled != proposed,
    }
