"""
inference.py — SmartSignal++ Multi-Step Traffic Signal Control
==============================================================
Evaluation script for the OpenEnv hackathon grader.

Episode flow (per scenario, 150 steps):
  Checkpoint 1 (step   1): LLM observes initial grid → decides which intersections to switch
  Checkpoint 2 (step  51): LLM observes updated grid → adapts decisions
  Checkpoint 3 (step 101): LLM observes updated grid → final decisions
  Score = throughput efficiency in [0.01, 0.99] from obs.metadata["score"]

This matches the GRPO training setup exactly:
  3 LLM calls × 9 episodes = 27 total API calls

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

CHECKPOINT_INTERVAL = 50   # simulation steps between LLM decisions
MAX_CHECKPOINTS     = 3    # total LLM decisions per episode

SYSTEM_PROMPT = """\
You are a traffic signal controller managing a 4×4 city grid of 16 intersections (indices 0–15).

At each checkpoint you see the current grid state. Your task: decide which intersections to switch
from their current phase to the opposite phase, to clear the most blocked vehicles.

How to read the grid:
  phase NS  = North/South vehicles are currently moving; East/West are blocked
  phase EW  = East/West vehicles are currently moving; North/South are blocked
  * marker  = blocked direction has 4+ more vehicles than active direction → strong switch candidate
  pressure  = average queue of neighboring intersections → high means cascade risk nearby

Think step by step inside <thinking> tags, then output ONLY the intersection indices to switch
as comma-separated numbers (e.g. "3,7,12"). Use "none" if no switches are needed.

<thinking>
[Identify * markers — these are the clearest switch candidates]
[Check high-pressure intersections — preemptive switching prevents cascades]
[Avoid over-switching — unnecessary switches waste MIN_GREEN_TIME cycles]
</thinking>
3,7,12  ← example output format (replace with actual indices, or "none")
"""


# ── Grid state formatter ──────────────────────────────────────────────────────

def _format_checkpoint_state(obs, checkpoint: int, current_score: float) -> str:
    total_q = sum(
        cell.queue_north + cell.queue_south + cell.queue_east + cell.queue_west
        for cell in obs.grid
    )
    lines = [
        f"Step {obs.step_number}/{obs.max_steps} | "
        f"Checkpoint {checkpoint + 1}/{MAX_CHECKPOINTS} | "
        f"Score so far: {current_score:.4f} | "
        f"Total queued: {total_q}",
        "",
        "Grid (idx | row,col | phase | N  S  E  W | neighbor_pressure | * = switch candidate):",
    ]
    for cell in obs.grid:
        i  = cell.row * 4 + cell.col
        ph = cell.current_phase
        if ph == 0:   # NS active
            blocked = cell.queue_east  + cell.queue_west
            active  = cell.queue_north + cell.queue_south
        else:         # EW active
            blocked = cell.queue_north + cell.queue_south
            active  = cell.queue_east  + cell.queue_west
        flag      = " *" if blocked > active + 4 else ""
        phase_str = "NS" if ph == 0 else "EW"
        lines.append(
            f"  [{i:2d}] ({cell.row},{cell.col}) {phase_str}  "
            f"N:{cell.queue_north:2d} S:{cell.queue_south:2d} "
            f"E:{cell.queue_east:2d} W:{cell.queue_west:2d}  "
            f"pressure:{cell.neighbor_pressure:.1f}{flag}"
        )
    if obs.task_type == "hard" and obs.step_number < 60:
        lines.append("\nWARNING: Traffic shock incoming at step 60 — plan ahead.")
    lines.append("\nWhich intersections should switch phase? (comma-separated indices 0-15, or \"none\")")
    return "\n".join(lines)


# ── LLM: decide which intersections to switch at each checkpoint ──────────────

def _ask_llm_for_control(
    client: OpenAI,
    obs,
    checkpoint: int,
    current_score: float,
) -> tuple[List[int], Optional[str]]:
    """Call LLM at a checkpoint; returns (phase_actions list, error_or_None)."""
    try:
        state_text = _format_checkpoint_state(obs, checkpoint, current_score)
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": state_text},
            ],
            temperature=0.2,
            max_tokens=200,
            timeout=30.0,
        )
        raw = (resp.choices[0].message.content or "").strip()

        # Strip thinking block
        if "</thinking>" in raw:
            raw = raw.split("</thinking>", 1)[-1].strip()

        # "none" → no switches
        if raw.lower().strip() in ("none", "n/a", ""):
            return [0] * 16, None

        # Extract intersection indices 0–15
        nums = re.findall(r"\b(1?[0-9])\b", raw)
        idxs = list(set(int(n) for n in nums if 0 <= int(n) <= 15))

        if not idxs:
            return [0] * 16, "parse_failed_no_switches"

        phase_actions = [0] * 16
        for i in idxs:
            phase_actions[i] = 1
        return phase_actions, None

    except Exception as exc:
        print(f"[LLM_ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return [0] * 16, "llm_error_no_switches"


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

    obs = env.reset(task_type=task_type, seed=seed)

    # Adapt interval so every difficulty level gets exactly MAX_CHECKPOINTS decisions.
    # easy=50 steps → interval=16, medium=100 → interval=33, hard=150 → interval=50
    ckpt_interval = max(1, obs.max_steps // MAX_CHECKPOINTS)

    all_rewards:   List[float] = []
    step           = 0
    final_score    = 0.0
    current_score  = 0.0
    checkpoint     = 0
    phase_actions  = [0] * 16   # switches decided at each checkpoint
    llm_error: Optional[str] = None

    while not obs.done:
        step += 1
        is_checkpoint = (step - 1) % ckpt_interval == 0 and checkpoint < MAX_CHECKPOINTS

        if is_checkpoint:
            # Ask LLM which intersections to switch
            phase_actions, llm_error = _ask_llm_for_control(client, obs, checkpoint, current_score)
            switched = [i for i, a in enumerate(phase_actions) if a == 1]
            print(
                f"[INFO] task={task_label} ckpt={checkpoint + 1}/{MAX_CHECKPOINTS} "
                f"switch={switched} score_so_far={current_score:.4f}",
                flush=True,
            )
            checkpoint   += 1
            apply_actions = phase_actions
        else:
            apply_actions = [0] * 16   # hold phases between checkpoints

        action_obj = TrafficSignalAction(phase_actions=apply_actions)
        obs        = env.step(action_obj)

        reward = float(obs.reward) if obs.reward is not None else 0.0
        all_rewards.append(reward)
        current_score = obs.metadata.get("score", 0.0)
        final_score   = current_score

        # Log at checkpoint steps and the final step
        if is_checkpoint or obs.done:
            action_str = json.dumps(apply_actions, separators=(",", ":"))
            log_step(
                step=step,
                action=action_str,
                reward=reward,
                done=obs.done,
                error=llm_error if is_checkpoint else None,
            )
        elif step == 2:
            print(
                f"[INFO]  ... holding phases for {ckpt_interval - 1} steps, "
                f"next LLM decision at step {ckpt_interval + 1} ...",
                flush=True,
            )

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
