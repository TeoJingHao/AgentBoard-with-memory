from typing import TypedDict, List
import json
import os
import openai
from dotenv import load_dotenv
import re

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

class FailureReflection(TypedDict):
    failure_pattern: str
    proposed_skill_name: str
    proposed_condition: str
    proposed_instruction: str
    evidence: List[str]

FAILURE_REFLECTION_PROMPT = """
You are analyzing a failed ALFWorld trajectory to identify a reusable failure pattern
and propose a skill-library update.

Your job is DIAGNOSIS, not imitation.

Rules:
- Do NOT copy failed actions as if they were correct.
- Do NOT invent an exact successful action sequence unless the trajectory provides evidence for it.
- Focus on the missing capability, repeated mistake, or violated state/action constraint.
- The proposed change should be reusable across similar tasks, not tied to one object instance or ID.
- Use observable or tracked state whenever possible.
- Before proposing "modify", compare the proposed change against the existing
  skill's condition and instruction.

- If the proposed change is already semantically covered by an existing skill,
  return "keep" instead of "modify".

- Do not modify a skill merely because the agent failed to satisfy that skill's
  existing precondition.

- Distinguish between:
  (1) an incomplete skill, and
  (2) a missing upstream capability that prevented the skill from becoming applicable.

- A "check valid actions" observation only lists actions that are currently legal.
  It is NOT evidence that any listed action is a prerequisite, recommendation,
  or required next step.

- Do not infer hidden environment mechanics or prerequisites from the presence
  or absence of actions in a valid-action list.

- A causal claim about how to successfully complete an action must be supported
  by positive evidence such as:
  (1) a later successful corrective action,
  (2) an observation explicitly confirming success,
  (3) an increase in progress rate,
  or (4) an existing skill that already encodes the rule.

- Failed trajectories may support behavioral diagnoses such as repeated loops,
  interacting with irrelevant objects, or abandoning target search, even when
  they do not support a new environment-specific action rule.

Return ONLY valid JSON in exactly this format:

{
  "failure_pattern": "Reusable description of the missing capability or behavioral failure.",
  "proposed_skill_name": "Generic name for the skill that could address this failure.",
  "proposed_condition": "Observable or tracked state in which this skill should become applicable.",
  "proposed_instruction": "Reusable behavior that should address the diagnosed failure without inventing unsupported environment mechanics.",
  "evidence": [
    "Concrete trajectory evidence.",
    "Concrete trajectory evidence."
  ]
}
"""

def build_failure_reflection_user_prompt(item, library):
    micro_skills = library.get("micro_skills", {})

    reflection_steps = []

    for step in item["trajectory"]:
        cleaned_step = dict(step)

        if step["action"].strip().lower() == "check valid actions":
            cleaned_step["observation"] = (
                "[Valid-action list omitted. Do not infer prerequisites "
                "or recommended actions from this step.]"
            )

        reflection_steps.append(cleaned_step)

    payload = {
    "trajectory": {
        "example_id": item["example_id"],
        "goal": item["goal"],
        "task_family": item["task_family"],
        "success": item["success"],
        "progress_rate": item["progress_rate"],
        "steps": reflection_steps,
    },
    "derived_failure_signals": derive_failure_signals(item),
    "active_micro_skills": micro_skills,
}

    return json.dumps(payload, indent=2, ensure_ascii=False)

def parse_failure_reflection_response(text: str) -> FailureReflection:
    text = text.strip()

    if text.startswith("```json"):
        text = text[len("```json"):].strip()

    if text.startswith("```"):
        text = text[len("```"):].strip()

    if text.endswith("```"):
        text = text[:-3].strip()

    data = json.loads(text)

    required_fields = [
        "failure_pattern",
        "proposed_skill_name",
        "proposed_condition",
        "proposed_instruction",
        "evidence",
    ]

    for field in required_fields:
        if field not in data:
            raise ValueError(f"Missing required field: {field}")

    if not isinstance(data["evidence"], list):
        raise ValueError("evidence must be a list")

    return data

def reflect_failure(
    item,
    library,
    model: str = "gpt-4o-mini",
) -> FailureReflection:
    user_prompt = build_failure_reflection_user_prompt(item, library)

    response = openai.ChatCompletion.create(
        model=model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": FAILURE_REFLECTION_PROMPT,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
    )

    text = response["choices"][0]["message"]["content"]

    return parse_failure_reflection_response(text)

def derive_failure_signals(item):
    goal = item["goal"].lower()

    match = re.search(
        r"\b(?:clean|hot|cool|cold)\s+(?:(?:a|an|the|some)\s+)?([a-zA-Z0-9_]+)\b",
        goal,
    )
    target_object = match.group(1) if match else None

    target_observed = False
    target_picked = False
    irrelevant_objects_picked = []

    consecutive_checks = 0
    max_consecutive_checks = 0

    for step in item["trajectory"]:
        action = step["action"].strip().lower()
        observation = step["observation"].lower()

        # Ignore valid-action lists as evidence that the target was observed.
        if (
            target_object
            and action != "check valid actions"
            and re.search(
                rf"\b{re.escape(target_object)} \d+\b",
                observation,
            )
        ):
            target_observed = True

        if (
            target_object
            and re.search(
                rf"you pick up the {re.escape(target_object)} \d+",
                observation,
            )
        ):
            target_picked = True

        take_match = re.match(
            r"take ([a-zA-Z0-9_]+) \d+ from",
            action,
        )

        if take_match:
            picked_object = take_match.group(1)

            if target_object and picked_object != target_object:
                irrelevant_objects_picked.append(picked_object)

        if action == "check valid actions":
            consecutive_checks += 1
            max_consecutive_checks = max(
                max_consecutive_checks,
                consecutive_checks,
            )
        else:
            consecutive_checks = 0

    made_progress = any(
        float(step["progress_rate"]) > 0
        for step in item["trajectory"]
    )

    return {
        "target_object": target_object,
        "target_observed": target_observed,
        "target_picked": target_picked,
        "irrelevant_objects_picked": sorted(
            set(irrelevant_objects_picked)
        ),
        "max_consecutive_check_valid_actions": max_consecutive_checks,
        "made_progress": made_progress,
    }

def reflection_to_micro_skill_candidate(
    reflection: FailureReflection,
    task_family: str,
):
    return {
        "name": reflection["proposed_skill_name"],
        "task_family": task_family,
        "condition": reflection["proposed_condition"],
        "instruction": reflection["proposed_instruction"],
        "failure_notes": reflection["evidence"],
    }


