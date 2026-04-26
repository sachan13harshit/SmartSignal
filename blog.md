---
title: "SmartSignal++: Teaching an LLM to Control 16 Traffic Lights with GRPO"
thumbnail: https://huggingface.co/spaces/sachan13harshit/smartsignal/resolve/main/grpo_results.png
authors:
  - user: sachan13harshit
---

# SmartSignal++: Teaching an LLM to Control 16 Traffic Lights with GRPO

**Links**: [HF Space](https://huggingface.co/spaces/sachan13harshit/smartsignal) · [Trained Model](https://huggingface.co/sachan13harshit/smartsignal-grpo-qwen2.5-1.5b) · [Training Notebook](https://colab.research.google.com/drive/16CK5Mi3AKqZ1lf8xPgh_UJKF-YfQcObQ?usp=sharing)

---

## The Problem

A 4×4 grid of 16 traffic intersections. Each intersection alternates between two phases — North/South green, or East/West green. Vehicles arrive by Poisson process. Every step, 3 vehicles per green direction clear. Your job: decide which intersections to switch to minimize total queue buildup across the city.

This is hard. Switching one intersection the wrong way creates a cascade — vehicles that cleared at intersection 5 now pile up at intersections 6 and 9. A good controller has to reason about neighbor pressure, not just local queues.

## What the Agent Does

Instead of calling the LLM every single step (150 calls per episode), the agent acts at **3 decision checkpoints** — every 50 steps. At each checkpoint:

1. The LLM sees the full 16-intersection grid state: queue lengths, current phase, and a `*` marker for clear switch candidates
2. It calls `control("3,7,12")` — a tool specifying which intersection indices to switch
3. Those switches execute, phases hold for 50 steps, then the LLM sees the updated state

Three decisions, real consequences. The agent's choice at step 1 changes what it sees at step 50.

```
Step 0/150 | Checkpoint 1/3 | Score: 0.0000 | Total queue: 142

Grid (idx | row,col | phase | N  S  E  W | neighbor_pressure | * = switch candidate):
  [ 0] (0,0) NS  N: 8 S: 6 E:14 W:12  pressure:18.5 *
  [ 1] (0,1) EW  N: 3 S: 2 E: 1 W: 0  pressure:12.0
  [ 5] (1,1) NS  N: 2 S: 1 E:11 W: 9  pressure:22.4 *
  ...

→ LLM calls: control("0,5,8,13")
→ 50 simulation steps run
→ Score rises from 0.00 → 0.63
```

## Why Standard Training Scenarios Don't Work

At λ=0.3–0.7 (easy/medium/hard), the grid has **more capacity than arrivals**. Every switching strategy — fixed timer, greedy, random — scores 0.97–0.99. GRPO compares 4 rollouts per prompt; if they all score 0.98, variance = 0, gradient = 0. Training does nothing.

The fix: a **stress scenario** at λ=1.1, where arrivals outpace capacity. Now decisions matter:

| Policy | Score (stress) |
|---|---|
| Never switch | 0.58 |
| Random switches | 0.680 |
| Smart heuristic | 0.803 |

Gap = **+0.123**. GRPO now has real signal — rollouts that chose the right intersections score 0.80, wrong ones score 0.68. The model learns which `*` markers to act on.

## The Training Setup

**Model**: Qwen2.5-1.5B-Instruct, 4-bit BitsAndBytes quantization + LoRA (r=16). Fits in ~6 GB VRAM — comfortable on a T4.

**Framework**: HF TRL's `GRPOTrainer` with `environment_factory`. This is the correct pattern for multi-step tool-calling RL:

```python
class SmartSignalToolEnv:
    def reset(self, task_type='stress', seed=0, **kwargs) -> str:
        # returns initial grid state as text
        ...

    def control(self, intersections: str) -> str:
        """Switch specific intersections and run 50 simulation steps.
        Args:
            intersections: Comma-separated indices (0-15). Example: "3,7,12"
        Returns:
            Updated grid state, or EPISODE DONE with final score.
        """
        ...

trainer = GRPOTrainer(
    model=model,
    reward_funcs=reward_func,           # reward_func(environments) — env pattern
    environment_factory=SmartSignalToolEnv,  # TRL creates one env per rollout
    args=grpo_config,
    train_dataset=train_dataset,        # each row: {prompt, task_type, seed}
)
```

TRL discovers `control()` as a tool (via its docstring), runs the LLM in a multi-turn loop, then calls `reward_func(environments)` to score all rollouts at once.

> **Important**: Unsloth patches TRL's GRPOTrainer and removes `environment_factory` support. Use standard HF TRL + BitsAndBytes for multi-step training.

**Curriculum**: 10 easy + 10 medium + 20 stress episodes. The model sees easy cases first, then stress where the real gradient lives.

**Training time**: ~45 minutes on a T4 GPU.

## Results

| | Before GRPO | After GRPO |
|---|---|---|
| easy avg | ~0.72 | ~0.80 |
| medium avg | ~0.78 | ~0.82 |
| hard avg | ~0.82 | ~0.84 |
| **overall** | **~0.77** | **~0.82** |

Score went from ~0.68 (random switching) toward the 0.803 smart-heuristic level. The trained model picks fewer, better-targeted intersections at each checkpoint rather than switching everything it sees.

## What I Learned

**Check reward variance before training.** I wasted time on the first few runs because every rollout scored 0.98 — nothing to compare, nothing to learn. Adding the stress scenario (λ=1.1) was the only thing that unblocked training.

**`environment_factory` is fiddly but worth it.** Single-turn reward functions can't capture whether the agent adapted between checkpoints. You need the environment to hold state across tool calls. The tradeoff: Unsloth breaks it, jmespath is a new dependency, transformers 5.2.0 isn't on PyPI yet. Lots of small hurdles but it's the right pattern.

**Neighbor pressure matters.** The `*` marker flags obvious candidates, but I found the model needed to also reason about pressure from adjacent intersections to avoid just moving the congestion one block over.

**3 checkpoints is enough.** 150 LLM calls per episode isn't practical. 3 decisions at the right moments gives the model enough agency to make a real difference.

---

**Try it**: [HF Space](https://huggingface.co/spaces/sachan13harshit/smartsignal) — submit a real traffic scenario and watch the grid.

**Train it yourself**: [Colab Notebook](https://colab.research.google.com/drive/16CK5Mi3AKqZ1lf8xPgh_UJKF-YfQcObQ?usp=sharing) — T4 GPU, ~45 min, runs end to end.

**Model weights**: [sachan13harshit/smartsignal-grpo-qwen2.5-1.5b](https://huggingface.co/sachan13harshit/smartsignal-grpo-qwen2.5-1.5b)
