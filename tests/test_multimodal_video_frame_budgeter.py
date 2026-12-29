import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from multimodal_video_frame_budgeter import (
    BudgetPolicy,
    PrioritySegment,
    VideoBudgetError,
    VideoSpec,
    plan_video_budget,
)
from multimodal_video_frame_budgeter.cli import main


class TestMultimodalVideoFrameBudgeter(unittest.TestCase):
    def test_short_video_fits_single_pass_within_budget(self):
        video = VideoSpec(duration_sec=60.0, has_audio=True)
        policy = BudgetPolicy(max_context_tokens=32_768, prompt_reserve_tokens=2_768)
        plan = plan_video_budget(video, policy)
        self.assertTrue(plan.single_pass)
        self.assertEqual(len(plan.windows), 1)
        self.assertLessEqual(plan.windows[0].total_tokens, 30_000)

    def test_priority_segment_boosts_sampling_density(self):
        video = VideoSpec(
            duration_sec=40.0,
            priority_segments=(PrioritySegment(start_sec=10.0, end_sec=20.0, label="goal", boost_factor=2.0),),
        )
        policy = BudgetPolicy(max_context_tokens=15_000, prompt_reserve_tokens=1_000, min_fps=0.5, max_fps=2.0)
        plan = plan_video_budget(video, policy)
        priority_frames = [f for f in plan.windows[0].frames if f.priority_label == "goal"]
        self.assertTrue(len(priority_frames) > 0)

    def test_long_video_partitions_into_overlapping_windows(self):
        video = VideoSpec(duration_sec=2400.0, has_audio=True)
        policy = BudgetPolicy(max_context_tokens=18_000, prompt_reserve_tokens=2_000, min_fps=0.5, window_overlap_sec=5.0)
        plan = plan_video_budget(video, policy)
        self.assertFalse(plan.single_pass)
        self.assertGreater(len(plan.windows), 1)
        for win in plan.windows:
            self.assertLessEqual(win.total_tokens, 16_000)
        self.assertLess(plan.windows[1].start_sec, plan.windows[0].end_sec)

    def test_disallow_windowing_raises_when_budget_exceeded(self):
        video = VideoSpec(duration_sec=3600.0)
        policy = BudgetPolicy(max_context_tokens=5_000, prompt_reserve_tokens=1_000, min_fps=0.5, allow_windowing=False)
        with self.assertRaises(VideoBudgetError):
            plan_video_budget(video, policy)

    def test_invalid_inputs_raise_video_budget_error(self):
        with self.assertRaises(VideoBudgetError):
            VideoSpec(duration_sec=-5.0)
        with self.assertRaises(VideoBudgetError):
            BudgetPolicy(min_fps=2.0, max_fps=1.0)

    def test_cli_demo_and_input_file(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        demo_out = json.loads(buf.getvalue())
        self.assertTrue(demo_out["short_video_plan"]["single_pass"])
        self.assertFalse(demo_out["long_video_plan"]["single_pass"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "video.json"
            p.write_text(
                json.dumps({"video": {"duration_sec": 30.0}, "policy": {"max_context_tokens": 12000}}),
                encoding="utf-8",
            )
            out = io.StringIO()
            with redirect_stdout(out):
                rc2 = main(["--input", str(p), "--json"])
            self.assertEqual(rc2, 0)
            self.assertTrue(json.loads(out.getvalue())["single_pass"])


if __name__ == "__main__":
    unittest.main()
