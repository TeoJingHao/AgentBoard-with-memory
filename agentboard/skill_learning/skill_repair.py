from typing import List, TypedDict
import json
import os

import openai
from dotenv import load_dotenv
from agentboard.skill_learning.skill_state import validate_state_requirements
from agentboard.skill_learning.skill_normalization import generalize_instance_ids


load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")


class StateRequirements(TypedDict, total=False):
    target_in_inventory: bool
    target_visible: bool


class RepairedMicroSkill(TypedDict):
    name: str
    condition: str
    state_requirements: StateRequirements
    instruction: str
    failure_notes: List[str]
    repair_reason: str


def _extract_json_object(text: str) -> dict:
    text = text.strip()

    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in response: {text}")

    return json.loads(text[start:end + 1])


def build_skill_repair_prompt(
    candidate: dict,
    validation_feedback: str,
) -> str:
    return f"""
A candidate micro-skill was rejected by validation.

Your job is to make a SMALL, EVIDENCE-BASED repair to the skill.

Original candidate:
{json.dumps(candidate, indent=2)}

Validation feedback:
{validation_feedback}

Rules:
1. Preserve the original skill's intent.
2. Change only what is necessary to address the validation failure.
3. Do NOT invent unsupported environment actions or hidden mechanics.
4. Do NOT copy a failed action merely because it appeared in the trajectory.
5. Instructions must be grounded in ALFWorld action patterns.
6. Prefer only concrete actions such as:
   - "go to <receptacle>"
   - "open <container>"
   - "take <object> from <receptacle>"
7. Do NOT instruct the agent to "search", "look for", "inspect", or "find"
   as if those were executable actions.
8. If the target is not visible, instruct the agent to move to another
   plausible receptacle using "go to ...", then react to the new observation.
9. Keep the SAME skill name.
10. Express machine-checkable preconditions in "state_requirements".
11. Currently supported state requirement keys are ONLY:
    - "target_in_inventory": true/false
    - "target_visible": true/false
    - "at_sinkbasin": true/false
    - "current_container_closed": true/false
12. Include only requirements that are genuinely necessary for this skill.
13. Do NOT invent additional state requirement keys.
14. Keep useful existing failure notes and add the new validation failure if useful.
15. Return JSON only.

Required format:
{{
  "name": "{candidate['name']}",
  "condition": "...",
  "state_requirements": {{
    "target_in_inventory": false,
    "target_visible": false
  }},
  "instruction": "...",
  "failure_notes": ["..."],
  "repair_reason": "..."
}}
""".strip()


def parse_skill_repair_response(
    response: str,
    original_name: str,
) -> RepairedMicroSkill:
    data = _extract_json_object(response)

    required_fields = {
        "name",
        "condition",
        "state_requirements",
        "instruction",
        "failure_notes",
        "repair_reason",
    }

    missing = required_fields - set(data.keys())
    if missing:
        raise ValueError(f"Missing repair fields: {sorted(missing)}")

    if data["name"] != original_name:
        raise ValueError(
            f"Repair must keep skill name '{original_name}', "
            f"got '{data['name']}'"
        )

    if not isinstance(data["failure_notes"], list):
        raise ValueError("failure_notes must be a list")

    state_requirements = data["state_requirements"]

    if not isinstance(state_requirements, dict):
        raise ValueError("state_requirements must be an object")

    validate_state_requirements(state_requirements)

    for field in ("condition", "instruction", "repair_reason"):
        if not isinstance(data[field], str) or not data[field].strip():
            raise ValueError(f"{field} must be a non-empty string")

    data["condition"] = generalize_instance_ids(
        data["condition"]
    )
    data["instruction"] = generalize_instance_ids(
        data["instruction"]
    )
    data["failure_notes"] = [
        generalize_instance_ids(note)
        for note in data["failure_notes"]
    ]

    return data


def repair_rejected_skill(
    candidate: dict,
    validation_feedback: str,
    model: str = "gpt-4o-mini",
) -> RepairedMicroSkill:
    prompt = build_skill_repair_prompt(candidate, validation_feedback)

    response = openai.ChatCompletion.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You repair reusable agent skills using validation evidence. "
                    "Make bounded edits and never invent unsupported actions."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        temperature=0,
    )

    text = response["choices"][0]["message"]["content"]

    return parse_skill_repair_response(
        text,
        original_name=candidate["name"],
    )
