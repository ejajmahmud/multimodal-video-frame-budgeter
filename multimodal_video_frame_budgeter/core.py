"""Core token-aware FPS, resolution tier, and sliding-window planner for long videos."""
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_TIER_TOKENS: Dict[str, int] = {
    "low": 85,
    "medium": 258,
    "high": 516,
    "ultra": 1032,
}
TIER_ORDER: Tuple[str, ...] = ("ultra", "high", "medium", "low")


class VideoBudgetError(ValueError):
    """Raised on invalid video dimensions, token budgets, or unsatisfiable constraints."""


@dataclass(frozen=True)
class PrioritySegment:
    """High-importance time interval deserving higher sampling density."""

    start_sec: float
    end_sec: float
    label: str = "priority"
    boost_factor: float = 2.0

    def __post_init__(self) -> None:
        if self.start_sec < 0 or self.end_sec <= self.start_sec:
            raise VideoBudgetError("PrioritySegment must satisfy 0 <= start_sec < end_sec")
        if self.boost_factor < 1.0:
            raise VideoBudgetError("PrioritySegment boost_factor must be >= 1.0")


@dataclass(frozen=True)
class VideoSpec:
    """Metadata describing the source video timeline."""

    duration_sec: float
    native_fps: float = 30.0
    has_audio: bool = False
    audio_tokens_per_sec: float = 32.0
    priority_segments: Tuple[PrioritySegment, ...] = ()

    def __post_init__(self) -> None:
        if self.duration_sec <= 0:
            raise VideoBudgetError("duration_sec must be positive")
        if self.native_fps <= 0:
            raise VideoBudgetError("native_fps must be positive")
        if self.audio_tokens_per_sec < 0:
            raise VideoBudgetError("audio_tokens_per_sec must be non-negative")


@dataclass(frozen=True)
class BudgetPolicy:
    """Constraints for multimodal token limits, FPS bounds, and windowing."""

    max_context_tokens: int = 32_768
    prompt_reserve_tokens: int = 2_048
    min_fps: float = 0.25
    max_fps: float = 2.0
    preferred_tier: Optional[str] = None
    allow_windowing: bool = True
    window_overlap_sec: float = 4.0
    max_frames_per_window: int = 180
    tier_token_costs: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_TIER_TOKENS))

    def __post_init__(self) -> None:
        if self.max_context_tokens <= self.prompt_reserve_tokens:
            raise VideoBudgetError("max_context_tokens must exceed prompt_reserve_tokens")
        if self.min_fps <= 0 or self.max_fps < self.min_fps:
            raise VideoBudgetError("FPS bounds must satisfy 0 < min_fps <= max_fps")
        if self.window_overlap_sec < 0:
            raise VideoBudgetError("window_overlap_sec must be non-negative")
        if self.max_frames_per_window <= 0:
            raise VideoBudgetError("max_frames_per_window must be positive")
        if self.preferred_tier is not None and self.preferred_tier not in self.tier_token_costs:
            raise VideoBudgetError(f"Unknown preferred_tier {self.preferred_tier!r}")


@dataclass(frozen=True)
class FrameSample:
    """Single sampled video frame timestamp and metadata."""

    timestamp_ms: int
    tier: str
    tokens: int
    priority_label: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp_ms": self.timestamp_ms,
            "tier": self.tier,
            "tokens": self.tokens,
            "priority_label": self.priority_label,
        }


@dataclass(frozen=True)
class WindowPlan:
    """Single model inference window covering a time span of the video."""

    window_index: int
    start_sec: float
    end_sec: float
    tier: str
    frame_count: int
    frame_tokens: int
    audio_tokens: int
    total_tokens: int
    frames: List[FrameSample]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "window_index": self.window_index,
            "start_sec": round(self.start_sec, 3),
            "end_sec": round(self.end_sec, 3),
            "tier": self.tier,
            "frame_count": self.frame_count,
            "frame_tokens": self.frame_tokens,
            "audio_tokens": self.audio_tokens,
            "total_tokens": self.total_tokens,
            "frames": [f.to_dict() for f in self.frames],
        }


@dataclass(frozen=True)
class FrameBudgetPlan:
    """Complete frame-sampling and windowing plan for a video."""

    selected_tier: str
    base_fps: float
    single_pass: bool
    available_tokens_per_window: int
    total_frames: int
    total_estimated_tokens: int
    windows: List[WindowPlan]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "selected_tier": self.selected_tier,
            "base_fps": round(self.base_fps, 4),
            "single_pass": self.single_pass,
            "available_tokens_per_window": self.available_tokens_per_window,
            "total_frames": self.total_frames,
            "total_estimated_tokens": self.total_estimated_tokens,
            "windows": [w.to_dict() for w in self.windows],
        }


def _segment_for_time(t_sec: float, segments: Sequence[PrioritySegment]) -> Optional[PrioritySegment]:
    for seg in segments:
        if seg.start_sec <= t_sec <= seg.end_sec:
            return seg
    return None


def _generate_window_frames(
    start_sec: float,
    end_sec: float,
    base_fps: float,
    tier: str,
    tokens_per_frame: int,
    video: VideoSpec,
    max_fps_cap: float,
) -> List[FrameSample]:
    frames: List[FrameSample] = []
    t = start_sec
    eps = 1e-9
    while t <= end_sec + eps:
        seg = _segment_for_time(t, video.priority_segments)
        eff_fps = min(max_fps_cap, base_fps * (seg.boost_factor if seg else 1.0))
        eff_fps = min(eff_fps, video.native_fps)
        frames.append(
            FrameSample(
                timestamp_ms=int(round(t * 1000.0)),
                tier=tier,
                tokens=tokens_per_frame,
                priority_label=seg.label if seg else None,
            )
        )
        step = 1.0 / eff_fps
        t += step
    return frames


def _estimate_priority_multiplier(video: VideoSpec, start_sec: float, end_sec: float) -> float:
    dur = max(1e-6, end_sec - start_sec)
    extra = 0.0
    for seg in video.priority_segments:
        overlap = max(0.0, min(end_sec, seg.end_sec) - max(start_sec, seg.start_sec))
        if overlap > 0:
            extra += (overlap / dur) * (seg.boost_factor - 1.0)
    return 1.0 + extra


def plan_video_budget(video: VideoSpec, policy: Optional[BudgetPolicy] = None) -> FrameBudgetPlan:
    """Compute an optimal resolution tier, base FPS, and sliding-window schedule."""
    pol = policy or BudgetPolicy()
    available_budget = pol.max_context_tokens - pol.prompt_reserve_tokens
    audio_rate = video.audio_tokens_per_sec if video.has_audio else 0.0
    total_audio_tokens = int(math.ceil(video.duration_sec * audio_rate))

    candidate_tiers = [pol.preferred_tier] if pol.preferred_tier else [t for t in TIER_ORDER if t in pol.tier_token_costs]

    # Try single-pass fit first from highest tier to lowest
    selected_tier: Optional[str] = None
    selected_fps: Optional[float] = None
    single_pass = False

    max_fps_limit = min(pol.max_fps, video.native_fps)
    min_fps_limit = min(pol.min_fps, max_fps_limit)
    priority_mult = _estimate_priority_multiplier(video, 0.0, video.duration_sec)

    for tier in candidate_tiers:
        tpf = pol.tier_token_costs[tier]
        frame_token_budget = available_budget - total_audio_tokens
        if frame_token_budget <= tpf:
            continue
        max_frames_by_tokens = frame_token_budget // tpf
        max_frames_allowed = min(max_frames_by_tokens, pol.max_frames_per_window)
        feasible_fps = max_frames_allowed / (video.duration_sec * priority_mult)
        if feasible_fps >= min_fps_limit:
            selected_tier = tier
            selected_fps = min(max_fps_limit, feasible_fps)
            single_pass = True
            break

    if single_pass and selected_tier is not None and selected_fps is not None:
        tpf = pol.tier_token_costs[selected_tier]
        # Verify actual frame count with priority segments fits budget; trim base_fps slightly if needed
        fps = selected_fps
        frames = _generate_window_frames(0.0, video.duration_sec, fps, selected_tier, tpf, video, max_fps_limit)
        while (len(frames) * tpf + total_audio_tokens > available_budget or len(frames) > pol.max_frames_per_window) and fps > min_fps_limit:
            fps = max(min_fps_limit, fps * 0.9)
            frames = _generate_window_frames(0.0, video.duration_sec, fps, selected_tier, tpf, video, max_fps_limit)
            if fps == min_fps_limit:
                break

        if len(frames) * tpf + total_audio_tokens <= available_budget and len(frames) <= pol.max_frames_per_window:
            frame_tok = len(frames) * tpf
            win = WindowPlan(
                window_index=0,
                start_sec=0.0,
                end_sec=video.duration_sec,
                tier=selected_tier,
                frame_count=len(frames),
                frame_tokens=frame_tok,
                audio_tokens=total_audio_tokens,
                total_tokens=frame_tok + total_audio_tokens,
                frames=frames,
            )
            return FrameBudgetPlan(
                selected_tier=selected_tier,
                base_fps=fps,
                single_pass=True,
                available_tokens_per_window=available_budget,
                total_frames=len(frames),
                total_estimated_tokens=win.total_tokens,
                windows=[win],
            )

    if not pol.allow_windowing:
        raise VideoBudgetError("Video cannot fit within single-pass token budget and allow_windowing is False")

    # Sliding-window fallback: pick highest tier that supports min_fps in a viable window duration
    chosen_tier = pol.preferred_tier or "medium"
    if pol.preferred_tier is None:
        for tier in ("high", "medium", "low", "ultra"):
            if tier in pol.tier_token_costs:
                chosen_tier = tier
                break

    tpf = pol.tier_token_costs[chosen_tier]
    tokens_per_sec_at_min = min_fps_limit * tpf * priority_mult + audio_rate
    if tokens_per_sec_at_min <= 0:
        raise VideoBudgetError("Invalid token rate")
    max_window_sec_by_tokens = available_budget / tokens_per_sec_at_min
    max_window_sec_by_frames = pol.max_frames_per_window / max(1e-6, min_fps_limit * priority_mult)
    window_sec = min(max_window_sec_by_tokens, max_window_sec_by_frames) * 0.9
    if window_sec <= pol.window_overlap_sec + 1.0:
        # Step down to lowest tier if overlap leaves too little window progress
        chosen_tier = min(pol.tier_token_costs, key=lambda k: pol.tier_token_costs[k])
        tpf = pol.tier_token_costs[chosen_tier]
        tokens_per_sec_at_min = min_fps_limit * tpf * priority_mult + audio_rate
        max_window_sec_by_tokens = available_budget / tokens_per_sec_at_min
        max_window_sec_by_frames = pol.max_frames_per_window / max(1e-6, min_fps_limit * priority_mult)
        window_sec = min(max_window_sec_by_tokens, max_window_sec_by_frames) * 0.9

    if window_sec <= pol.window_overlap_sec:
        raise VideoBudgetError("Token budget too small to accommodate window_overlap_sec")

    stride_sec = window_sec - pol.window_overlap_sec
    windows: List[WindowPlan] = []
    start = 0.0
    idx = 0
    while start < video.duration_sec - 1e-6:
        end = min(video.duration_sec, start + window_sec)
        frames = _generate_window_frames(start, end, min_fps_limit, chosen_tier, tpf, video, max_fps_limit)
        while len(frames) > pol.max_frames_per_window or len(frames) * tpf + int(math.ceil((end - start) * audio_rate)) > available_budget:
            if len(frames) <= 1:
                raise VideoBudgetError("Single frame exceeds available token budget")
            frames.pop()
        aud_tok = int(math.ceil((end - start) * audio_rate))
        frm_tok = len(frames) * tpf
        windows.append(
            WindowPlan(
                window_index=idx,
                start_sec=start,
                end_sec=end,
                tier=chosen_tier,
                frame_count=len(frames),
                frame_tokens=frm_tok,
                audio_tokens=aud_tok,
                total_tokens=frm_tok + aud_tok,
                frames=frames,
            )
        )
        if end >= video.duration_sec - 1e-6:
            break
        start += stride_sec
        idx += 1

    return FrameBudgetPlan(
        selected_tier=chosen_tier,
        base_fps=min_fps_limit,
        single_pass=False,
        available_tokens_per_window=available_budget,
        total_frames=sum(w.frame_count for w in windows),
        total_estimated_tokens=sum(w.total_tokens for w in windows),
        windows=windows,
    )
