"""
inference.py — SmartSignal++ Decentralized Multi-Agent Traffic Signal Control
=============================================================================
Evaluation script for the OpenEnv hackathon grader.

Episode flow (per scenario):
  1. reset() → LLM called ONCE with initial grid state → chooses a strategy
  2. All steps → smart heuristic executes using the LLM's chosen strategy
  3. Score = throughput efficiency in [0.01, 0.99] from obs.metadata["score"]

This keeps inference fast: 1 LLM call × 9 episodes = 9 total API calls.

Mandatory environment variables:
    HF_TOKEN      — Hugging Face / API key
    API_BASE_URL  — LLM API base URL  (default: HF router)
    MODEL_NAME    — Model identifier  (default: Qwen2.5-72B-Instruct)

Stdout format (required by hackathon grader):
    [START] task=<task> env=smartsignal model=<model>
    [STEP]  step=<n> action=<json> reward=<r> done=<bool> error=<msg|null>
    [END]   success=<bool> steps=<n> score=<score> rewards=<r1,...>
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import List, Optional

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

from dotenv import load_dotenv
from openai import OpenAI

from server.smartsignal_environment import SmartSignalEnvironment, SCENARIO_CONFIGS
from models import TrafficSignalAction

load_dotenv(_HERE / ".env")
load_dotenv(_HERE.parent / ".env")

# ── Config ────────────────────────────────────────────────────────────────────

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME   = os.getenv("MODEL_NAME",   "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN     = os.getenv("HF_TOKEN")
BENCHMARK    = "smartsignal"

TASK_TYPES = ["easy", "medium", "hard"]
SEEDS      = [0, 1, 2]

STRATEGIES = ["fixed", "greedy", "smart"]

SYSTEM_PROMPT = """\
You are an expert traffic engineer controlling a 4×4 grid of 16 traffic intersections.

Your job: analyse the initial grid state and choose the BEST control strategy.

Available strategies:
  "fixed"  — switch every 5 steps regardless of queues (simple timer)
  "greedy" — switch when the blocked direction has more waiting vehicles than the active direction
  "smart"  — switch when blocked vehicles + 0.3 × neighbor pressure exceeds active vehicles + 3
             (neighbour-aware: prevents cascading congestion across adjacent intersections)

Think step by step inside <thinking> tags, then output ONLY the strategy name.

<thinking>
[Examine total congestion, directional imbalance, neighbor pressures, shock risk]
[Choose the strategy that best addresses the current conditions]
</thinking>
fixed | greedy | smart
"""


# ── Strategy executors ────────────────────────────────────────────────────────

def _fixed_actions(grid, step_number: int, threshold: int = 5) -> List[int]:
    return [1 if step_number % threshold == 0 else 0 for _ in grid]


def _greedy_actions(grid) -> List[int]:
    actions = []
    for cell in grid:
        if cell.current_phase == 0:
            blocked = cell.queue_east  + cell.queue_west
            active  = cell.queue_north + cell.queue_south
        else:
            blocked = cell.queue_north + cell.queue_south
            active  = cell.queue_east  + cell.queue_west
        actions.append(1 if blocked > active + 2 else 0)
    return actions


def _smart_actions(grid) -> List[int]:
    actions = []
    for cell in grid:
        if cell.current_phase == 0:
            blocked = cell.queue_east  + cell.queue_west
            active  = cell.queue_north + cell.queue_south
        else:
            blocked = cell.queue_north + cell.queue_south
            active  = cell.queue_east  + cell.queue_west
        actions.append(1 if blocked + 0.3 * cell.neighbor_pressure > active * 1.3 + 6 else 0)
    return actions


def _run_strategy(strategy: str, grid, step_number: int) -> List[int]:
    if strategy == "fixed":
        return _fixed_actions(grid, step_number)
    elif strategy == "greedy":
        return _greedy_actions(grid)
    else:
        return _smart_actions(grid)


# ── LLM: choose strategy once per episode ────────────────────────────────────

def _build_strategy_prompt(obs) -> str:
    lines = [
        f"Task: {obs.task_type.upper()} | Max steps: {obs.max_steps}",
        f"Total initial congestion: {obs.total_congestion}",
        "",
        "Initial grid state (row,col | phase | N  S  E  W | neighbor_pressure):",
    ]
    for cell in obs.grid:
        phase = "NS↕" if cell.current_phase == 0 else "EW↔"
        lines.append(
            f"  ({cell.row},{cell.col}) {phase}  "
            f"N:{cell.queue_north:2d} S:{cell.queue_south:2d} "
            f"E:{cell.queue_east:2d} W:{cell.queue_west:2d}  "
            f"pressure:{cell.neighbor_pressure:.1f}"
        )
    if obs.task_type == "hard":
        lines.append("\nWARNING: A traffic shock (sudden surge) will hit a random intersection at step 60.")
    lines.append("\nChoose the best strategy: fixed | greedy | smart")
    return "\n".join(lines)


def _ask_llm_for_strategy(client: OpenAI, obs) -> tuple[str, Optional[str]]:
    """Call LLM once; returns (strategy_name, error_or_None)."""
    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": _build_strategy_prompt(obs)},
            ],
            temperature=0.2,
            max_tokens=300,
            timeout=30.0,
        )
        raw = (resp.choices[0].message.content or "").strip().lower()

        # Strip thinking block
        if "</thinking>" in raw:
            raw = raw.split("</thinking>", 1)[-1].strip()

        # Extract strategy name
        for s in STRATEGIES:
            if s in raw:
                return s, None

        return "smart", "parse_failed_used_smart"
    except Exception as exc:
        print(f"[LLM_ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return "smart", f"llm_error_used_smart"


# ── Logging ───────────────────────────────────────────────────────────────────

def log_start(task: str, model: str) -> None:
    print(f"[START] task={task} env={BENCHMARK} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    err = error if error else "null"
    print(
        f"[STEP] step={step} action={action} reward={reward:.4f} "
        f"done={str(done).lower()} error={err}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: list) -> None:
    rewards_str = ",".join(f"{r:.4f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} "
        f"score={score:.4f} rewards={rewards_str}",
        flush=True,
    )


# ── Episode runner ────────────────────────────────────────────────────────────

def run_episode(
    client:    OpenAI,
    env:       SmartSignalEnvironment,
    task_type: str,
    seed:      int,
) -> float:
    task_label = f"{task_type}_seed{seed}"
    log_start(task=task_label, model=MODEL_NAME)
    t0 = time.monotonic()

    # 1. Reset and ask LLM once for strategy
    obs = env.reset(task_type=task_type, seed=seed)
    strategy, llm_error = _ask_llm_for_strategy(client, obs)
    print(f"[INFO] task={task_label} strategy_chosen={strategy}", flush=True)

    # 2. Run full episode with chosen strategy (no more LLM calls)
    all_rewards: List[float] = []
    step        = 0
    final_score = 0.0

    while not obs.done:
        step += 1
        actions    = _run_strategy(strategy, obs.grid, obs.step_number)
        action_obj = TrafficSignalAction(phase_actions=actions)
        obs        = env.step(action_obj)

        reward = float(obs.reward) if obs.reward is not None else 0.0
        all_rewards.append(reward)
        final_score = obs.metadata.get("score", 0.0)

        action_str = json.dumps(actions, separators=(",", ":"))
        # Only log first step and last 2 steps to keep output clean
        if step <= 1 or obs.done or step == len(all_rewards):
            error_field = llm_error if step == 1 else None
            log_step(step=step, action=action_str, reward=reward, done=obs.done, error=error_field)
        elif step == 2:
            print(f"[INFO]  ... running {obs.max_steps - 2} more steps with strategy={strategy} ...", flush=True)

    elapsed = time.monotonic() - t0
    success = final_score >= 0.5

    log_end(success=success, steps=step, score=final_score, rewards=all_rewards)
    print(
        f"[TIMING] task={task_label} elapsed={elapsed:.1f}s "
        f"throughput={obs.cumulative_throughput} score={final_score:.4f}",
        flush=True,
    )
    return final_score


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    if not HF_TOKEN:
        print(
            "[ERROR] HF_TOKEN not set. Export HF_TOKEN=<your_token> before running.",
            file=sys.stderr,
        )
        sys.exit(1)

    client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)
    env    = SmartSignalEnvironment()

    all_scores: dict = {t: [] for t in TASK_TYPES}

    for task_type in TASK_TYPES:
        for seed in SEEDS:
            score = run_episode(client, env, task_type, seed)
            all_scores[task_type].append(score)
            print(flush=True)

    print("=" * 60, flush=True)
    print("FINAL SCORES — SmartSignal++", flush=True)
    for task_type, scores in all_scores.items():
        avg    = sum(scores) / len(scores)
        detail = "  ".join(f"{s:.4f}" for s in scores)
        print(f"  {task_type:8s}: avg={avg:.4f}  [{detail}]", flush=True)
    total_avg = sum(s for scores in all_scores.values() for s in scores) / (
        len(TASK_TYPES) * len(SEEDS)
    )
    print(f"  {'overall':8s}: avg={total_avg:.4f}", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
