import json
import re

from agents.vanilla_agent import VanillaAgent
from common.registry import registry


@registry.register_agent("SkillAgent")
class SkillAgent(VanillaAgent):

    def __init__(self, *args, skill_path="skills/alfworld_skills.json", **kwargs):
        super().__init__(*args, **kwargs)

        with open(skill_path, "r") as f:
            self.skills = json.load(f)

    @classmethod
    def from_config(cls, llm_model, config):
        memory_size = config.get("memory_size", 100)
        instruction = config.get("instruction", "")
        examples = config.get("examples", [])
        init_prompt_path = config.get("init_prompt_path", None)
        system_message = config.get(
            "system_message",
            "You are a helpful assistant."
        )
        check_actions = config.get("check_actions", None)
        check_inventory = config.get("check_inventory", None)
        use_parser = config.get("use_parser", True)
        need_goal = config.get("need_goal", False)

        skill_path = config.get(
            "skill_path",
            "skills/alfworld_skills.json"
        )

        return cls(
            llm_model,
            memory_size,
            examples,
            instruction,
            init_prompt_path,
            system_message,
            need_goal,
            check_actions,
            check_inventory,
            use_parser,
            skill_path=skill_path,
        )

    def select_generic_micro_skill(
        self,
        latest_obs,
        target_object,
        held_target,
    ):
        micro_skills = self.skills.get("micro_skills", {})
        # These already have deterministic state matchers.
        hardcoded_skills = {
            "open_closed_container",
            "pick_target",
            "clean_target_at_sink",
        }

        candidate_skills = {
            name: skill
            for name, skill in micro_skills.items()
            if name not in hardcoded_skills
        }

        if not candidate_skills:
            return None

        skill_lines = []

        for name, skill in candidate_skills.items():
            skill_lines.append(
                f"- {name}\n"
                f"  When: {skill['when']}\n"
                f"  Instruction: {skill['instruction']}"
            )

        selector_prompt = f"""
    Choose at most ONE micro-skill that is applicable to the CURRENT state.

    Goal target: {target_object}
    Held target: {held_target}
    Latest observation: {latest_obs}

    Available micro-skills:
    {chr(10).join(skill_lines)}

    Rules:
    - Select a skill only if its condition is supported by the current state.
    - Do not select a skill merely because it is generally useful for the task.
    - If no skill is clearly applicable, return NONE.
    - Return ONLY the exact skill name or NONE.
    """

        success, response = self.llm_model.generate(
            "You are a state-aware skill selector.",
            selector_prompt,
        )

        if not success:
            return None

        selected_name = response.strip()

        if selected_name == "NONE":
            return None

        if selected_name not in candidate_skills:
            return None

        return candidate_skills[selected_name]

    def make_prompt(
        self,
        need_goal=False,
        check_actions="check valid actions",
        check_inventory="inventory",
        system_message=""
    ):
        # First build the original VanillaAgent prompt.
        input_prompt = super().make_prompt(
            need_goal=need_goal,
            check_actions=check_actions,
            check_inventory=check_inventory,
            system_message=system_message
        )

        # Dynamically select at most one micro-skill for the current state.
        # Only inspect the latest observation and invoke at most one micro-skill.
        latest_obs = ""

        if self.memory and self.memory[-1][0] == "Observation":
            latest_obs = self.memory[-1][1]

        selected_skill = None

        # Extract the target object type from the goal.
        target_object = None
        if self.goal:
            match = re.search(
                r"\b(?:clean|hot|cool|cold)\s+(?:(?:a|an|the|some)\s+)?([a-zA-Z0-9_]+)\b",
                self.goal.lower()
            )
            if match:
                target_object = match.group(1)

        # Track whether the target object is currently being held.
        held_target = None

        if target_object:
            for kind, text in self.memory:
                if kind != "Observation" or not text:
                    continue

                picked = re.search(
                    rf"You pick up the ({re.escape(target_object)} \d+)",
                    text,
                    re.IGNORECASE
                )

                if picked:
                    held_target = picked.group(1).lower()
                    continue

                if held_target:
                    text_lower = text.lower()

                    if (
                        f"you put the {held_target}" in text_lower
                        or f"you drop the {held_target}" in text_lower
                    ):
                        held_target = None
        if latest_obs:
            obs_lower = latest_obs.lower()

            # Priority 1: current container is closed.
            if (
                "closed" in obs_lower
                and ("cabinet" in obs_lower or "drawer" in obs_lower)
            ):
                selected_skill = self.skills["micro_skills"]["open_closed_container"]

            # Priority 2: holding the true target and currently at a sinkbasin.
            elif held_target:
                sink_match = re.search(
                    r"\b(sinkbasin \d+)\b",
                    obs_lower
                )

                if sink_match:
                    selected_skill = self.skills["micro_skills"]["clean_target_at_sink"]

            # Priority 3: the true target object is visible here.
            if (
                selected_skill is None
                and target_object
                and "you see" in obs_lower
                and re.search(
                    rf"\b{re.escape(target_object)}\s+\d+\b",
                    obs_lower
                )
            ):
                selected_skill = self.skills["micro_skills"]["pick_target"]

        if selected_skill is None and latest_obs:
            selected_skill = self.select_generic_micro_skill(
                latest_obs=latest_obs,
                target_object=target_object,
                held_target=held_target,
            )

        if selected_skill is not None:
            skill_text = "\n\nRelevant micro-skill for the CURRENT state:\n"
            skill_text += "When: " + selected_skill["when"] + "\n"
            skill_text += "Instruction: " + selected_skill["instruction"] + "\n"

            action_marker = "\nAction: "

            if action_marker in input_prompt:
                before_action, after_action = input_prompt.rsplit(action_marker, 1)

                input_prompt = (
                    before_action
                    + skill_text
                    + action_marker
                    + after_action
                )
        return input_prompt