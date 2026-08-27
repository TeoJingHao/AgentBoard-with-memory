import os
import json
from typing import TypedDict, List

import openai
from dotenv import load_dotenv
from agentboard.skill_learning.skill_state import validate_state_requirements
from agentboard.skill_learning.skill_normalization import generalize_instance_ids
from agentboard.skill_learning.state_grounding import reconcile_state_requirements
import copy


load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

class TrajectoryStep(TypedDict):
    step: int
    action: str
    observation: str
    progress_rate: float


class TrajectoryInput(TypedDict):
    example_id: int
    goal: str
    task_family: str
    success: bool
    progress_rate: float
    trajectory: List[TrajectoryStep]


class MicroSkillCandidate(TypedDict):
    name: str
    task_family: str
    condition: str
    state_requirements: dict
    instruction: str
    failure_notes: List[str]

class SkillExtractionResult(TypedDict, total=False):
    status: str
    reason: str

    name: str
    task_family: str
    condition: str
    state_requirements: dict
    instruction: str
    failure_notes: List[str]

class SkillUpdateDecision(TypedDict):
    operation: str
    target_skill: str
    reason: str

class ResolvedMicroSkill(TypedDict):
    name: str
    when: str
    state_requirements: dict
    instruction: str
    failure_notes: List[str]


MICRO_SKILL_EXTRACTION_PROMPT = """
You are a skill extraction expert for an ALFWorld agent.

Your task is to analyze ONE past trajectory and extract ONE highly reusable
micro-skill that would help an agent act better in similar future tasks.

A micro-skill should describe:
1. WHEN the skill should be invoked.
2. WHAT the agent should do in that state.
3. Any important failure pattern or execution constraint supported by the trajectory.

Rules:
- Extract a micro-skill ONLY if the trajectory provides sufficient evidence
  for a reusable action pattern.

- A failed action by itself is NOT evidence that the action is correct.

- For failed trajectories, only extract a positive micro-skill when the trajectory
  later contains a successful correction that demonstrates what should be done instead.

- If the trajectory is unsuccessful and contains no successful corrective evidence,
  do not invent a new action pattern from the failed behavior.
- Prefer knowledge that is reusable across similar tasks.
- Do not hard-code instance IDs such as "soapbar 3", "cabinet 4", or "sinkbasin 1".
- Generalize concrete entities into roles such as <target>, <container>, <sinkbasin>, or <destination>.
- Do not invent rules that are not supported by the trajectory.
- Carefully compare failed actions with later successful actions.
- If a failed action is followed by a corrected action that succeeds, explicitly
  identify WHAT changed between the two actions.
- Preserve exact action syntax when syntax is the cause of success or failure.
- Never describe a correction as "retry the same method" if the successful action
  differs from the failed action.
- The instruction must state the concrete reusable action pattern, not vague advice
  such as "use the correct method" or "try again".
- Focus on execution-level knowledge rather than summarizing the whole task plan.
- Keep the condition and instruction concise and directly actionable.
- The condition MUST describe only observable or explicitly tracked execution state.
  It should be possible for program logic to evaluate the condition from the
  current observation, inventory, and tracked state.
- Do NOT describe intentions or goals in the condition.
  Avoid phrases such as "needs to", "wants to", "attempting to", or "should".
- Prefer concrete state predicates such as:
  "the target is in inventory",
  "the agent is currently at a sinkbasin",
  "the current container is closed",
  or "the target is visible at the current location".
- Do not put action syntax such as "using" or "with" inside the condition.
  Action syntax belongs in the instruction or failure_notes.
- Also express machine-checkable preconditions in "state_requirements".
- Supported state requirement keys are ONLY:
  "target_in_inventory",
  "target_visible",
  "at_sinkbasin",
  and "current_container_closed".
- State requirement values must be true or false.
- Include only requirements directly supported by the condition.
- If neither supported state is required, return an empty object {}.
- Do not invent additional state requirement keys.
- All output fields, including failure_notes, must be generalized.
  Do not include concrete instance IDs from the trajectory.
  Express failures using placeholders such as <target>, <container>,
  <sinkbasin>, and <destination>.

Return ONLY valid JSON.

If there is sufficient evidence for a reusable micro-skill, return:

{
  "status": "extract",
  "name": "generic_micro_skill_name",
  "task_family": "task_family",
  "condition": "Observable state condition for invoking this skill.",
  "state_requirements": {},
  "instruction": "Concrete reusable action pattern.",
  "failure_notes": [
    "Reusable failure pattern or execution constraint supported by the trajectory."
  ]
}

If the trajectory does NOT provide sufficient evidence for a correct reusable
action pattern, return:

{
  "status": "skip",
  "reason": "Brief explanation of why no reliable micro-skill should be extracted."
}
"""

SKILL_UPDATE_DECISION_PROMPT = """
You are a skill library update expert for an ALFWorld agent.

You will receive:
1. One newly extracted micro-skill candidate.
2. The current active micro-skill library.

Decide whether the candidate should be ADDed, used to MODIFY an existing skill,
or whether the existing library should be KEEPed unchanged.

Decision rules:

- ADD:
  Use when the candidate contains a reusable behavior that is not already
  semantically covered by any existing skill.

- MODIFY:
  Use when the candidate clearly corresponds to an existing skill, but adds
  important reusable knowledge that the existing skill is missing.
  Examples include a missing execution constraint, failure pattern, or
  necessary action syntax.

- KEEP:
  Use when an existing skill already covers the candidate's useful knowledge.
  Do not create duplicate skills merely because names or wording differ.

Important:
- Compare semantic meaning, not exact wording.
- Prefer KEEP over ADD when two skills describe the same state and behavior.
- Do not add task-specific instance IDs.
- Do not modify a skill unless the candidate contributes meaningful new
  information that could improve future execution.
- Return exactly one decision.

For target_skill:
- If operation is "keep" or "modify", use the exact name of the matching
  existing skill.
- If operation is "add", use the candidate's skill name.

Return ONLY valid JSON:

{
  "operation": "add | modify | keep",
  "target_skill": "skill_name",
  "reason": "Brief explanation of the decision."
}
"""

SKILL_MODIFY_PROMPT = """
You are a skill refinement expert for an ALFWorld agent.

You will receive:
1. One existing active micro-skill.
2. One newly extracted candidate skill that contains useful additional knowledge.

Your task is to merge them into ONE improved micro-skill.

Rules:
- Preserve all useful knowledge from the existing skill.
- Add only reusable knowledge supported by the candidate.
- Do not simply replace the existing skill with the candidate.
- Do not remove useful execution constraints or exact action syntax from the existing skill.
- Avoid duplicated or contradictory instructions.
- Keep the condition state-based and evaluable from observation, inventory, or tracked state.
- Express machine-checkable preconditions in "state_requirements".
- Supported keys are ONLY "target_in_inventory", "target_visible",
  "at_sinkbasin", and "current_container_closed".
- Values must be booleans.
- Use an empty object {} if neither supported requirement applies.
- Preserve useful structured requirements from the existing skill and candidate.
- Generalize all concrete object instance IDs.
- Keep the final skill concise and directly actionable.
- Use the existing skill's name.

Return ONLY valid JSON in exactly this format:

{
  "name": "existing_skill_name",
  "when": "Observable state condition for invoking this skill.",
  "state_requirements": {},
  "instruction": "Merged actionable instruction.",
  "failure_notes": [
    "Reusable failure pattern or execution constraint."
  ]
}
"""

def build_skill_update_user_prompt(
    candidate: MicroSkillCandidate,
    library: dict,
) -> str:
    """
    Build the user prompt for add / modify / keep decision.
    """
    candidate_text = json.dumps(
        candidate,
        ensure_ascii=False,
        indent=2,
    )

    micro_skills = library.get("micro_skills", {})

    library_text = json.dumps(
        micro_skills,
        ensure_ascii=False,
        indent=2,
    )

    return (
        f"## Candidate Micro-Skill\n"
        f"{candidate_text}\n\n"
        f"## Current Active Micro-Skill Library\n"
        f"{library_text}"
    )

def build_extraction_user_prompt(item: TrajectoryInput) -> str:
    """
    Convert one structured ALFWorld trajectory into the user message
    that will be given to the skill-extraction LLM.
    """
    trajectory_text = json.dumps(
        item["trajectory"],
        ensure_ascii=False,
        indent=2
    )

    return (
        f"Task family: {item['task_family']}\n"
        f"Goal: {item['goal']}\n"
        f"Success: {item['success']}\n"
        f"Final progress rate: {item['progress_rate']}\n\n"
        f"Trajectory:\n{trajectory_text}"
    )

def parse_micro_skill_response(text: str) -> SkillExtractionResult:
    """
    Parse and validate an extraction or skip response from the LLM.
    """
    text = text.strip()

    if text.startswith("```json"):
        text = text[len("```json"):].strip()

    if text.startswith("```"):
        text = text[len("```"):].strip()

    if text.endswith("```"):
        text = text[:-3].strip()

    data = json.loads(text)

    if "status" not in data:
        raise ValueError("Missing required field: status")

    if data["status"] not in {"extract", "skip"}:
        raise ValueError(
            f"Invalid status: {data['status']}. "
            "Expected 'extract' or 'skip'."
        )

    if data["status"] == "skip":
        if "reason" not in data:
            raise ValueError("Skip response must contain: reason")
        return data

    required_fields = [
        "name",
        "task_family",
        "condition",
        "state_requirements",
        "instruction",
        "failure_notes",
    ]

    for field in required_fields:
        if field not in data:
            raise ValueError(f"Missing required field: {field}")

    if not isinstance(data["failure_notes"], list):
        raise ValueError("failure_notes must be a list")

    validate_state_requirements(data["state_requirements"])

    # Deterministically remove task-specific ALFWorld instance IDs.
    if "condition" in data:
        data["condition"] = generalize_instance_ids(data["condition"])

    if "when" in data:
        data["when"] = generalize_instance_ids(data["when"])

    data["instruction"] = generalize_instance_ids(
        data["instruction"]
    )

    data["failure_notes"] = [
        generalize_instance_ids(note)
        for note in data["failure_notes"]
    ]

    return data

def extract_micro_skill(
    item: TrajectoryInput,
    model: str = "gpt-4o-mini",
) -> SkillExtractionResult:
    """
    Extract one reusable micro-skill from one ALFWorld trajectory.
    """
    user_prompt = build_extraction_user_prompt(item)

    response = openai.ChatCompletion.create(
        model=model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": MICRO_SKILL_EXTRACTION_PROMPT,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
    )

    text = response["choices"][0]["message"]["content"]

    result = parse_micro_skill_response(text)

    if result["status"] == "skip":
        return result

    grounded = reconcile_state_requirements(
        item,
        result,
    )

    return grounded["skill"]

def convert_agentboard_log(obj: dict) -> TrajectoryInput:
    """
    Convert one AgentBoard ALFWorld log object into TrajectoryInput.
    """
    steps = []

    for turn_name, turn in obj["trajectory"].items():
        step_num = int(turn_name.split()[-1])

        steps.append({
            "step": step_num,
            "action": turn["Action"],
            "observation": turn["Observation"],
            "progress_rate": float(turn["Progress Rate"]),
        })

    task_family = obj["task_name"].split("-")[0]

    if task_family.endswith("_in_recep"):
        task_family = task_family[:-len("_in_recep")]

    return {
        "example_id": int(obj["id"]),
        "goal": obj["goal"],
        "task_family": task_family,
        "success": bool(obj["is_done"]),
        "progress_rate": float(obj["progress_rate"]),
        "trajectory": steps,
    }

def save_micro_skill_candidate(
    skill: MicroSkillCandidate,
    source_example_id: int,
    output_dir: str = "skills/candidates",
) -> str:
    """
    Save an extracted micro-skill as a candidate without modifying
    the active skill library.
    """
    os.makedirs(output_dir, exist_ok=True)

    filename = f"example_{source_example_id}_{skill['name']}.json"
    path = os.path.join(output_dir, filename)

    payload = {
        "source_example_id": source_example_id,
        "skill": skill,
    }

    with open(path, "w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return path

def parse_skill_update_decision(text: str) -> SkillUpdateDecision:
    """
    Parse and validate an add / modify / keep decision from the LLM.
    """
    text = text.strip()

    if text.startswith("```json"):
        text = text[len("```json"):].strip()

    if text.startswith("```"):
        text = text[len("```"):].strip()

    if text.endswith("```"):
        text = text[:-3].strip()

    data = json.loads(text)

    required_fields = [
        "operation",
        "target_skill",
        "reason",
    ]

    for field in required_fields:
        if field not in data:
            raise ValueError(f"Missing required field: {field}")

    allowed_operations = {"add", "modify", "keep"}

    if data["operation"] not in allowed_operations:
        raise ValueError(
            f"Invalid operation: {data['operation']}. "
            f"Expected one of {sorted(allowed_operations)}"
        )

    return data

def decide_skill_update(
    candidate: MicroSkillCandidate,
    library: dict,
    model: str = "gpt-4o-mini",
) -> SkillUpdateDecision:
    """
    Decide whether a candidate skill should be added, used to modify
    an existing skill, or ignored because the library already covers it.
    """
    user_prompt = build_skill_update_user_prompt(
        candidate,
        library,
    )

    response = openai.ChatCompletion.create(
        model=model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": SKILL_UPDATE_DECISION_PROMPT,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
    )

    text = response["choices"][0]["message"]["content"]

    return parse_skill_update_decision(text)

def build_skill_modify_user_prompt(
    target_skill_name: str,
    existing_skill: dict,
    candidate: MicroSkillCandidate,
) -> str:
    """
    Build the user prompt for merging an existing skill with a candidate.
    """
    existing_payload = {
        "name": target_skill_name,
        **existing_skill,
    }

    existing_text = json.dumps(
        existing_payload,
        ensure_ascii=False,
        indent=2,
    )

    candidate_text = json.dumps(
        candidate,
        ensure_ascii=False,
        indent=2,
    )

    return (
        f"## Existing Active Micro-Skill\n"
        f"{existing_text}\n\n"
        f"## New Candidate Micro-Skill\n"
        f"{candidate_text}"
    )

def parse_resolved_micro_skill(text: str) -> ResolvedMicroSkill:
    """
    Parse and validate a merged micro-skill returned by the LLM.
    """
    text = text.strip()

    if text.startswith("```json"):
        text = text[len("```json"):].strip()

    if text.startswith("```"):
        text = text[len("```"):].strip()

    if text.endswith("```"):
        text = text[:-3].strip()

    data = json.loads(text)

    required_fields = [
        "name",
        "when",
        "state_requirements",
        "instruction",
        "failure_notes",
    ]

    for field in required_fields:
        if field not in data:
            raise ValueError(f"Missing required field: {field}")

    if not isinstance(data["failure_notes"], list):
        raise ValueError("failure_notes must be a list")

    validate_state_requirements(data["state_requirements"])

    # Deterministically remove task-specific ALFWorld instance IDs.
    if "condition" in data:
        data["condition"] = generalize_instance_ids(data["condition"])

    if "when" in data:
        data["when"] = generalize_instance_ids(data["when"])

    data["instruction"] = generalize_instance_ids(
        data["instruction"]
    )

    data["failure_notes"] = [
        generalize_instance_ids(note)
        for note in data["failure_notes"]
    ]

    return data

def resolve_modified_skill(
    target_skill_name: str,
    existing_skill: dict,
    candidate: MicroSkillCandidate,
    model: str = "gpt-4o-mini",
) -> ResolvedMicroSkill:
    """
    Merge an existing active skill with useful knowledge from a candidate.
    """
    user_prompt = build_skill_modify_user_prompt(
        target_skill_name,
        existing_skill,
        candidate,
    )

    response = openai.ChatCompletion.create(
        model=model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": SKILL_MODIFY_PROMPT,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
    )

    text = response["choices"][0]["message"]["content"]

    resolved = parse_resolved_micro_skill(text)

    if resolved["name"] != target_skill_name:
        raise ValueError(
            f"Resolved skill name mismatch: "
            f"expected {target_skill_name}, got {resolved['name']}"
        )

    return resolved

def build_modified_library_candidate(
    library: dict,
    resolved_skill: ResolvedMicroSkill,
) -> dict:
    """
    Create a modified COPY of the active skill library.
    The original library is not changed.
    """
    candidate_library = copy.deepcopy(library)

    skill_name = resolved_skill["name"]

    skill_entry = {
        "when": resolved_skill["when"],
        "instruction": resolved_skill["instruction"],
        "failure_notes": resolved_skill["failure_notes"],
    }

    if resolved_skill.get("state_requirements") is not None:
        skill_entry["state_requirements"] = copy.deepcopy(
            resolved_skill["state_requirements"]
        )

    candidate_library["micro_skills"][skill_name] = skill_entry

    return candidate_library

def save_library_candidate(
    candidate_library: dict,
    output_path: str = "skills/candidates/alfworld_skills_candidate.json",
) -> str:
    """
    Save a candidate skill library without modifying the active library.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(
            candidate_library,
            f,
            ensure_ascii=False,
            indent=2,
        )

    return output_path

def build_added_library_candidate(
    library,
    candidate,
):
    candidate_library = copy.deepcopy(library)

    micro_skills = candidate_library.setdefault("micro_skills", {})

    skill_name = candidate["name"]

    if skill_name in micro_skills:
        raise ValueError(
            f"Cannot add skill '{skill_name}': skill already exists."
        )

    skill_entry = {
        "when": candidate["condition"],
        "instruction": candidate["instruction"],
        "failure_notes": candidate["failure_notes"],
    }

    if candidate.get("state_requirements") is not None:
        skill_entry["state_requirements"] = copy.deepcopy(
            candidate["state_requirements"]
        )

    micro_skills[skill_name] = skill_entry

    return candidate_library
