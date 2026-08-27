import re


FORBIDDEN_PSEUDO_ACTION_PATTERNS = {
    "search": r"\bsearch(?:ed|es|ing)?\b",
    "find": r"\bfind(?:s|ing)?\b",
    "look_for": r"\blook(?:ing)?\s+for\b",
    "inspect": r"\binspect(?:s|ed|ing)?\b",
}


def check_instruction_grounding(
    instruction: str,
) -> dict:
    """
    Detect pseudo-actions that are not executable ALFWorld actions.

    This checker is deliberately conservative: it does not try to
    validate the entire natural-language instruction. It only rejects
    known pseudo-actions that previously caused grounding failures.
    """
    text = (instruction or "").lower()

    violations = []

    for name, pattern in FORBIDDEN_PSEUDO_ACTION_PATTERNS.items():
        matches = re.findall(
            pattern,
            text,
            flags=re.IGNORECASE,
        )

        if matches:
            violations.append(name)

    return {
        "grounded": len(violations) == 0,
        "violations": violations,
    }
