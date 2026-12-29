"""CLI entrypoint for multimodal-video-frame-budgeter."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import BudgetPolicy, PrioritySegment, VideoBudgetError, VideoSpec, plan_video_budget


def _demo_plan() -> dict:
    short_video = VideoSpec(
        duration_sec=120.0,
        has_audio=True,
        priority_segments=[PrioritySegment(start_sec=30.0, end_sec=45.0, label="anomaly", boost_factor=2.0)],
    )
    long_video = VideoSpec(duration_sec=1800.0, has_audio=True)
    p1 = plan_video_budget(short_video, BudgetPolicy(max_context_tokens=32_768))
    p2 = plan_video_budget(long_video, BudgetPolicy(max_context_tokens=24_000, min_fps=0.25))
    return {"short_video_plan": p1.to_dict(), "long_video_plan": p2.to_dict()}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="multimodal-video-frame-budgeter",
        description="Plan FPS, resolution tiers, and sliding-window frame budgets for multimodal video.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in short and long video budget demos")
    parser.add_argument("--input", type=str, help="Path to JSON file with video and policy config")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    if args.demo:
        out = _demo_plan()
        if args.json:
            print(json.dumps({"demo": True, **out}, indent=2))
        else:
            s = out["short_video_plan"]
            l = out["long_video_plan"]
            print(f"short: tier={s['selected_tier']} fps={s['base_fps']} windows={len(s['windows'])}")
            print(f"long:  tier={l['selected_tier']} fps={l['base_fps']} windows={len(l['windows'])}")
        return 0

    if not args.input:
        parser.error("Provide --input <path> or --demo")

    try:
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "video" not in raw:
            raise VideoBudgetError("Input JSON must contain a 'video' object")
        v_raw = dict(raw["video"])
        segs = tuple(PrioritySegment(**s) for s in v_raw.pop("priority_segments", []))
        video = VideoSpec(**v_raw, priority_segments=segs)
        p_raw = raw.get("policy") or {}
        policy = BudgetPolicy(**p_raw) if p_raw else None
        plan = plan_video_budget(video, policy)
    except (OSError, json.JSONDecodeError, TypeError, VideoBudgetError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(plan.to_dict(), indent=2))
    else:
        print(
            f"tier={plan.selected_tier} base_fps={plan.base_fps:.3f} single_pass={plan.single_pass} "
            f"windows={len(plan.windows)} total_frames={plan.total_frames} tokens={plan.total_estimated_tokens}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
