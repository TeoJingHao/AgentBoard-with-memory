from .vanilla_agent import VanillaAgent
from .react_agent import ReactAgent
from common.registry import registry
from .skill_agent import SkillAgent

__all__ = ["VanillaAgent", "ReactAgent", "SkillAgent"]


def load_agent(name, config, llm_model):
    agent = registry.get_agent_class(name).from_config(llm_model, config)
    return agent
