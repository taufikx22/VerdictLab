"""Judge adapter factory and exports."""

from verdictlab.domain.models import JudgeConfig
from verdictlab.judges.adapters.anthropic_adapter import AnthropicJudgeAdapter
from verdictlab.judges.adapters.openai_adapter import OpenAIJudgeAdapter
from verdictlab.judges.adapters.simulated import SimulatedJudgeAdapter, default_simulated_configs
from verdictlab.judges.base import DiskJudgeCache, JudgeAdapter


def build_judge_adapter(
    config: JudgeConfig, cache: DiskJudgeCache | None = None
) -> JudgeAdapter:
    """Instantiate the right adapter implementation for a JudgeConfig."""
    if config.provider == "simulated":
        return SimulatedJudgeAdapter(config, cache=cache)
    if config.provider in {"openai", "openai_compatible"}:
        return OpenAIJudgeAdapter(config, cache=cache)
    if config.provider == "anthropic":
        return AnthropicJudgeAdapter(config, cache=cache)
    raise ValueError(f"Unsupported judge provider: '{config.provider}'")


__all__ = [
    "AnthropicJudgeAdapter",
    "DiskJudgeCache",
    "JudgeAdapter",
    "OpenAIJudgeAdapter",
    "SimulatedJudgeAdapter",
    "build_judge_adapter",
    "default_simulated_configs",
]
