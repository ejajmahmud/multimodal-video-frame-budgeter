"""Multimodal Video FPS, Resolution Tier, and Sliding-Window Token Budget Planner."""
from .core import (
    DEFAULT_TIER_TOKENS,
    BudgetPolicy,
    FrameBudgetPlan,
    FrameSample,
    PrioritySegment,
    VideoBudgetError,
    VideoSpec,
    WindowPlan,
    plan_video_budget,
)

__version__ = "0.1.0"
__all__ = [
    "DEFAULT_TIER_TOKENS",
    "BudgetPolicy",
    "FrameBudgetPlan",
    "FrameSample",
    "PrioritySegment",
    "VideoBudgetError",
    "VideoSpec",
    "WindowPlan",
    "plan_video_budget",
]
