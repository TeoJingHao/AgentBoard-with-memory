import re


INSTANCE_PATTERN = re.compile(
    r"\b([a-zA-Z][a-zA-Z0-9_]*)\s+\d+\b"
)


def generalize_instance_ids(text: str) -> str:
    """
    Replace ALFWorld instance-specific entity IDs with reusable placeholders.

    Examples:
    sinkbasin 1  -> <sinkbasin>
    cabinet 3    -> <cabinet>
    plate 2      -> <plate>
    """
    if not text:
        return text

    return INSTANCE_PATTERN.sub(
        lambda match: f"<{match.group(1).lower()}>",
        text,
    )
