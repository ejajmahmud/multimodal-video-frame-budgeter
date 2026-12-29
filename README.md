# Multimodal Video Frame Budgeter ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Multimodal Video Frame Budgeter Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/multimodal-video-frame-budgeter/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/multimodal-video-frame-budgeter?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/multimodal-video-frame-budgeter/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Multimodal Video Frame Budgeter** is a production-ready developer tool and connector: Plans optimal FPS sampling, resolution tiers, and sliding-window frame budgets under strict multimodal token limits.

---

## 🚀 Problem Statement

Sending raw high-FPS video frames to multimodal models either blows past context token limits on long recordings or drops critical motion segments when naive uniform downsampling is used.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Video["VideoSpec & Priority Segments"] --> Budget["Token Ceiling Calculator"]
    Policy["BudgetPolicy & Tiers"] --> Budget
    Budget --> Solver["Resolution Tier & FPS Solver"]
    Solver --> Win["Sliding-Window Partitioner"]
    Win --> Plan["FrameBudgetPlan & Timestamps"]
```

---

## 📊 Performance Benchmarks

| Metric | Fixed 1 FPS High-Res | Naive Uniform Cap | Multimodal Video Budgeter | Improvement |
|---|---|---|---|---|
| Token Overflow Risk | High on >10m video | Low | Hard token ceiling + audio reserve | **Zero context overflows** |
| Action Window Fidelity | Equal everywhere | Blurs key moments | Priority-segment FPS boost | **Higher event recall** |
| Long-Video Coverage | Truncated tail | Single degraded pass | Overlapping sliding windows | **Full-duration analysis** |

---

## 🛠️ Installation & Quickstart

```bash
pip install multimodal_video_frame_budgeter
```

### Python API

```python
from multimodal_video_frame_budgeter import BudgetPolicy, PrioritySegment, VideoSpec, plan_video_budget

video = VideoSpec(
    duration_sec=180.0,
    has_audio=True,
    priority_segments=[PrioritySegment(start_sec=45.0, end_sec=60.0, label="checkout", boost_factor=2.0)],
)
policy = BudgetPolicy(max_context_tokens=32_000, prompt_reserve_tokens=2_000, min_fps=0.2, max_fps=2.0)
plan = plan_video_budget(video, policy)
print(plan.selected_tier, plan.base_fps, len(plan.windows), plan.total_estimated_tokens)
```

### CLI Usage

```bash
multimodal-video-frame-budgeter --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
