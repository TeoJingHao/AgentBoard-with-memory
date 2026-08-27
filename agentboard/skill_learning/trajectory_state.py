import re
from typing import Dict, List, Optional


def extract_target_object(goal: str) -> Optional[str]:
    match = re.search(
        r"\b(?:clean|hot|cool|cold)\s+"
        r"(?:(?:a|an|the|some)\s+)?"
        r"([a-zA-Z0-9_]+)\b",
        goal.lower(),
    )

    return match.group(1) if match else None


def build_current_state(
    current_location: Optional[str],
    held_target: Optional[str],
    target_visible: bool,
    current_container_closed: bool,
) -> Dict[str, bool]:
    return {
        "target_in_inventory": held_target is not None,
        "target_visible": target_visible,
        "at_sinkbasin": (
            current_location is not None
            and current_location.startswith("sinkbasin ")
        ),
        "current_container_closed": current_container_closed,
    }


def reconstruct_pre_action_states(item: dict) -> List[dict]:
    """
    Reconstruct machine-checkable state immediately BEFORE each action.

    Important:
    - "check valid actions" does not change world state.
    - Valid-action lists are not treated as visibility/location evidence.
    """

    target_object = extract_target_object(item["goal"])

    current_location = None
    held_target = None
    target_visible = False
    current_container_closed = False

    results = []

    for step in item["trajectory"]:
        action = step["action"].strip()
        observation = step["observation"] or ""

        # State immediately BEFORE this action.
        results.append({
            "step": step["step"],
            "action": action,
            "state": build_current_state(
                current_location=current_location,
                held_target=held_target,
                target_visible=target_visible,
                current_container_closed=current_container_closed,
            ),
            "current_location": current_location,
            "held_target": held_target,
        })

        action_lower = action.lower()
        obs_lower = observation.lower()

        # ----------------------------------------------------
        # Valid-action queries do NOT modify tracked world state.
        # ----------------------------------------------------
        if action_lower == "check valid actions":
            continue

        # ----------------------------------------------------
        # Location tracking
        # ----------------------------------------------------
        go_match = re.fullmatch(
            r"go to ([a-zA-Z0-9_]+ \d+)",
            action_lower,
        )

        if go_match and "nothing happens" not in obs_lower:
            current_location = go_match.group(1)
            current_container_closed = False

        # ----------------------------------------------------
        # Inventory tracking
        # ----------------------------------------------------
        if target_object:
            picked = re.search(
                rf"you pick up the "
                rf"({re.escape(target_object)} \d+)",
                obs_lower,
            )

            if picked:
                held_target = picked.group(1)

            if held_target and (
                f"you put the {held_target}" in obs_lower
                or f"you drop the {held_target}" in obs_lower
            ):
                held_target = None

        # ----------------------------------------------------
        # Visibility tracking
        # Only ordinary environment observations count.
        # ----------------------------------------------------
        if target_object:
            target_visible = (
                "you see" in obs_lower
                and re.search(
                    rf"\b{re.escape(target_object)} \d+\b",
                    obs_lower,
                ) is not None
            )

        # A successful pickup removes the target from visible state.
        if held_target and "you pick up the" in obs_lower:
            target_visible = False

        # ----------------------------------------------------
        # Closed-container tracking
        # ----------------------------------------------------
        current_container_closed = (
            "closed" in obs_lower
            and (
                re.search(r"\bcabinet \d+\b", obs_lower) is not None
                or re.search(r"\bdrawer \d+\b", obs_lower) is not None
            )
        )

        if "you open the" in obs_lower:
            current_container_closed = False

    return results
