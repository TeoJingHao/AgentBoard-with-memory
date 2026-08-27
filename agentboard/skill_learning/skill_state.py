from typing import Dict


SUPPORTED_STATE_REQUIREMENTS = {
    "target_in_inventory",
    "target_visible",
    "at_sinkbasin",
    "current_container_closed",
}


def validate_state_requirements(
    requirements: Dict[str, bool],
) -> None:
    if not isinstance(requirements, dict):
        raise ValueError(
            "state_requirements must be an object"
        )

    unsupported = (
        set(requirements)
        - SUPPORTED_STATE_REQUIREMENTS
    )

    if unsupported:
        raise ValueError(
            f"Unsupported state requirements: "
            f"{sorted(unsupported)}"
        )

    for state_name, state_value in requirements.items():
        if not isinstance(state_value, bool):
            raise ValueError(
                f"State requirement '{state_name}' "
                f"must be boolean"
            )


def is_state_compatible(
    requirements: Dict[str, bool],
    current_state: Dict[str, bool],
) -> bool:
    if not requirements:
        return True

    for state_name, expected_value in requirements.items():
        if state_name not in current_state:
            return False

        if current_state[state_name] != expected_value:
            return False

    return True


STATE_REQUIREMENT_DESCRIPTIONS = {
    ("target_in_inventory", True):
        "the target object is in inventory",
    ("target_in_inventory", False):
        "the target object is not in inventory",
    ("target_visible", True):
        "the target object is visible at the current location",
    ("target_visible", False):
        "the target object is not visible at the current location",
    ("at_sinkbasin", True):
        "the agent is currently at a sinkbasin",
    ("at_sinkbasin", False):
        "the agent is not currently at a sinkbasin",
    ("current_container_closed", True):
        "the current container is closed",
    ("current_container_closed", False):
        "the current container is not closed",
}


def render_state_condition(requirements: Dict[str, bool]) -> str:
    """
    Render structured state requirements into a canonical
    human-readable condition.

    Structured requirements are the source of truth.
    """
    validate_state_requirements(requirements)

    if not requirements:
        return "No additional structured state requirement."

    parts = []

    for state_name in (
        "target_in_inventory",
        "target_visible",
        "at_sinkbasin",
        "current_container_closed",
    ):
        if state_name not in requirements:
            continue

        key = (
            state_name,
            requirements[state_name],
        )

        parts.append(
            STATE_REQUIREMENT_DESCRIPTIONS[key]
        )

    return " and ".join(parts)
