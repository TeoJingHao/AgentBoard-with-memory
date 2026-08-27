import json
import re

from agents.vanilla_agent import VanillaAgent
from common.registry import registry
from agentboard.skill_learning.skill_state import is_state_compatible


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
    def is_skill_state_compatible(
        self,
        skill,
        current_state,
    ):
        requirements = skill.get("state_requirements", {})

        return is_state_compatible(
            requirements,
            current_state,
        )

    def find_known_instance(self, object_type):
        """
        Find a concrete ALFWorld instance that has appeared in
        episode observations, e.g. sinkbasin 1.

        This grounds abstract skill parameters to environment
        entities already observed by the agent.
        """
        pattern = re.compile(
            rf"\b({re.escape(object_type)} \d+)\b",
            re.IGNORECASE,
        )

        for kind, text in reversed(self.memory):
            if kind != "Observation" or not text:
                continue

            match = pattern.search(text)

            if match:
                return match.group(1).lower()

        return None

    def infer_runtime_context(self):
        """
        Reconstruct lightweight runtime context from episode memory.

        Returns:
            latest_world_obs:
                Latest real environment observation, excluding helper
                observations produced by "check valid actions" and
                "inventory".

            current_location:
                Most recent successfully reached location inferred from
                "go to <location>" actions.
        """
        latest_world_obs = ""
        current_location = None
        pending_action = None

        for kind, text in self.memory:
            if not text:
                continue

            if kind == "Action":
                pending_action = text.strip().lower()
                continue

            if kind != "Observation":
                continue

            obs_lower = text.lower()

            if pending_action:
                go_match = re.match(
                    r"^go to ([a-zA-Z0-9_]+ \d+)$",
                    pending_action,
                )

                if (
                    go_match
                    and "nothing happens" not in obs_lower
                ):
                    current_location = go_match.group(1)

            # Helper observations describe available actions or
            # inventory rather than the currently visible world.
            is_helper_observation = (
                pending_action == "check valid actions"
                or pending_action == "inventory"
            )

            # "Nothing happens" contains no new world-state evidence.
            # Preserve the last meaningful world observation instead of
            # letting a failed action erase known state.
            is_state_neutral_observation = (
                "nothing happens" in obs_lower
            )

            if (
                not is_helper_observation
                and not is_state_neutral_observation
            ):
                latest_world_obs = text

            pending_action = None

        return latest_world_obs, current_location

    def select_generic_micro_skill(
        self,
        latest_obs,
        target_object,
        current_state,
    ):
        micro_skills = self.skills.get("micro_skills", {})
        # These already have deterministic state matchers.
        hardcoded_skills = {
            "open_closed_container",
            "pick_target",
            "clean_target_at_sink",
            "go_to_sink_with_target",
        }

        candidate_skills = {
            name: skill
            for name, skill in micro_skills.items()
            if (
                name not in hardcoded_skills
                and self.is_skill_state_compatible(
                    skill,
                    current_state,
                )
            )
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
    Current structured state: {json.dumps(current_state)}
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
        # Never carry a deterministic action across interaction turns.
        self._forced_skill_action = None

        # First build the original VanillaAgent prompt.
        input_prompt = super().make_prompt(
            need_goal=need_goal,
            check_actions=check_actions,
            check_inventory=check_inventory,
            system_message=system_message
        )

        # Dynamically select at most one micro-skill for the current state.
        # Only inspect the latest observation and invoke at most one micro-skill.
        latest_obs, current_location = (
            self.infer_runtime_context()
        )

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

        requires_clean = (
            self.goal is not None
            and re.search(
                r"\bclean\b",
                self.goal.lower(),
            ) is not None
        )

        # Track whether the target object is currently being held,
        # and whether a concrete target instance has already been cleaned.
        held_target = None
        cleaned_targets = set()

        if target_object:
            for kind, text in self.memory:
                if kind != "Observation" or not text:
                    continue

                text_lower = text.lower()

                cleaned = re.search(
                    rf"You clean the ({re.escape(target_object)} \d+)",
                    text,
                    re.IGNORECASE
                )

                if cleaned:
                    cleaned_targets.add(
                        cleaned.group(1).lower()
                    )

                picked = re.search(
                    rf"You pick up the ({re.escape(target_object)} \d+)",
                    text,
                    re.IGNORECASE
                )

                if picked:
                    held_target = picked.group(1).lower()
                    continue

                if held_target:
                    if (
                        f"you put the {held_target}" in text_lower
                        or f"you drop the {held_target}" in text_lower
                    ):
                        held_target = None

        target_clean = (
            held_target is not None
            and held_target in cleaned_targets
        )
        target_visible = False

        if latest_obs and target_object:
            latest_obs_lower = latest_obs.lower()
            target_visible = (
                "you see" in latest_obs_lower
                and re.search(
                    rf"\\b{re.escape(target_object)}\\s+\\d+\\b",
                    latest_obs_lower
                ) is not None
            )

        latest_obs_lower = (
            latest_obs.lower()
            if latest_obs
            else ""
        )

        at_sinkbasin = (
            current_location is not None
            and re.match(
                r"^sinkbasin \d+$",
                current_location,
            ) is not None
        )

        at_container = (
            current_location is not None
            and (
                re.match(
                    r"^cabinet \d+$",
                    current_location,
                ) is not None
                or re.match(
                    r"^drawer \d+$",
                    current_location,
                ) is not None
            )
        )

        current_container_closed = (
            at_container
            and "closed" in latest_obs_lower
        )

        current_state = {
            "target_in_inventory": held_target is not None,
            "target_visible": target_visible,
            "at_sinkbasin": at_sinkbasin,
            "current_container_closed": current_container_closed,
            "target_clean": target_clean,
        }

        if latest_obs:
            obs_lower = latest_obs.lower()

            # Priority 1:
            # Holding the target for a cleaning task and already at sink.
            if (
                held_target
                and requires_clean
                and not target_clean
                and current_state["at_sinkbasin"]
            ):
                selected_skill = self.skills["micro_skills"][
                    "clean_target_at_sink"
                ]

            # Priority 2:
            # Holding a dirty target but not yet at a sink.
            elif (
                held_target
                and requires_clean
                and not target_clean
                and not current_state["at_sinkbasin"]
            ):
                selected_skill = self.skills["micro_skills"][
                    "go_to_sink_with_target"
                ]

            # Priority 3: current container is closed.
            elif current_state["current_container_closed"]:
                selected_skill = self.skills["micro_skills"][
                    "open_closed_container"
                ]

            # Priority 4: the true target object is visible here.
            elif target_visible:
                selected_skill = self.skills["micro_skills"][
                    "pick_target"
                ]

        if selected_skill is None and latest_obs:
            selected_skill = self.select_generic_micro_skill(
                latest_obs=latest_obs,
                target_object=target_object,
                current_state=current_state,
            )

        if selected_skill is not None:
            grounded_instruction = selected_skill["instruction"]

            go_sink_skill = self.skills.get(
                "micro_skills",
                {},
            ).get(
                "go_to_sink_with_target"
            )

            if selected_skill is go_sink_skill:
                known_sink = self.find_known_instance(
                    "sinkbasin"
                )

                if known_sink:
                    grounded_instruction = (
                        "Your NEXT action should be exactly: "
                        f"go to {known_sink}. "
                        "Keep holding the target object."
                    )

                    # This skill has resolved to one concrete,
                    # executable ALFWorld action. Do not ask the LLM
                    # to reinterpret it.
                    self._forced_skill_action = (
                        f"go to {known_sink}"
                    )

            clean_sink_skill = self.skills.get(
                "micro_skills",
                {},
            ).get(
                "clean_target_at_sink"
            )

            if (
                selected_skill is clean_sink_skill
                and held_target
                and current_location
            ):
                grounded_instruction = (
                    "Your NEXT action should be exactly: "
                    f"clean {held_target} with {current_location}."
                )

                self._forced_skill_action = (
                    f"clean {held_target} with {current_location}"
                )

            skill_text = "\n\nRelevant micro-skill for the CURRENT state:\n"
            skill_text += "When: " + selected_skill["when"] + "\n"
            skill_text += "Instruction: " + grounded_instruction + "\n"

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


    def run(self, init_prompt_dict=None):
        """
        Run one interaction turn.

        A skill may optionally resolve to one concrete grounded action.
        In that case, execute it directly instead of treating the skill
        merely as soft LLM guidance.
        """
        if init_prompt_dict is not None:
            self.init_prompt_dict = init_prompt_dict
            self.instruction = init_prompt_dict["instruction"]
            self.examples = init_prompt_dict["examples"]

        system_message = self.init_prompt_dict["system_msg"]

        input_prompt = self.make_prompt(
            need_goal=self.need_goal,
            check_actions=self.check_actions,
            check_inventory=self.check_inventory,
            system_message=system_message,
        )

        self.log_example_prompt(input_prompt)

        forced_action = getattr(
            self,
            "_forced_skill_action",
            None,
        )

        if forced_action is not None:
            return True, forced_action

        success, action = self.llm_model.generate(
            system_message,
            input_prompt,
        )

        if success and self.use_parser:
            action = self.action_parser_for_special_llms(
                action
            )

        return success, action
