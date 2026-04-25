"""
Data models for SmartSignal++ — Decentralized Multi-Agent Traffic Signal Control.

A 4×4 grid of 16 intersections, each controlled by an autonomous agent.
Each agent observes local queue lengths (N, S, E, W), current signal phase,
and a compressed neighbor-pressure signal, then decides to keep or switch phase.

  state = (N, S, E, W, phase, neighbor_pressure)   per intersection
  action ∈ {0, 1}                                   per intersection (0=keep, 1=switch)
  episode = up to max_steps timesteps               (multi-step)

Theme: Multi-Agent Interactions (Theme #1)
"""

from __future__ import annotations

from typing import List, Literal, Optional

from openenv.core.env_server.types import Action, Observation
from pydantic import BaseModel, Field


# ── Action ───────────────────────────────────────────────────────────────────

class TrafficSignalAction(Action):
    """
    Phase decisions for all 16 intersections submitted in one step.

    phase_actions[i] corresponds to intersection i in row-major order:
      i = row * 4 + col   (row, col each in 0..3)

    Values:
      0 → maintain current signal phase
      1 → switch to the alternate phase (subject to MIN_GREEN_TIME guard)

    An LLM agent should reason about each intersection's local queues and
    neighbor pressure before deciding to switch. Erratic switching is penalised.
    """

    phase_actions: List[Literal[0, 1]] = Field(
        ...,
        description=(
            "Binary phase decision for each of the 16 intersections (row-major). "
            "0 = keep current phase, 1 = switch to alternate phase."
        ),
        min_length=16,
        max_length=16,
    )


# ── Per-intersection snapshot ─────────────────────────────────────────────────

class IntersectionState(BaseModel):
    """Real-time snapshot of one intersection in the 4×4 grid."""

    row: int = Field(..., description="Grid row (0–3, top to bottom)")
    col: int = Field(..., description="Grid column (0–3, left to right)")

    queue_north: int = Field(..., description="Vehicles queued heading north")
    queue_south: int = Field(..., description="Vehicles queued heading south")
    queue_east:  int = Field(..., description="Vehicles queued heading east")
    queue_west:  int = Field(..., description="Vehicles queued heading west")

    current_phase: int = Field(
        ...,
        description="Active signal phase: 0 = North-South green, 1 = East-West green",
    )
    neighbor_pressure: float = Field(
        ...,
        description="Average total queue of directly adjacent intersections (1-hop)",
    )
    phase_timer: int = Field(
        ...,
        description="Steps the current phase has been continuously active",
    )
    total_queue: int = Field(
        ...,
        description="Sum of all four directional queues at this intersection",
    )


# ── Observation ───────────────────────────────────────────────────────────────

class TrafficSignalObservation(Observation):
    """
    Full grid state returned after each reset() or step().

    Contains per-intersection snapshots (grid) plus episode-level metrics.
    An LLM agent receives this as a structured prompt and must output
    phase_actions for all 16 intersections to minimise network congestion.

    Reward (exposed via .reward field from base Observation):
      r = (-queue * 0.5 - neighbor_pressure * 0.3 + throughput - switches * 0.1)
          / max(1, total_vehicles)
    """

    # Full 4×4 grid — 16 entries in row-major order
    grid: List[IntersectionState] = Field(
        default_factory=list,
        description="State of all 16 intersections, row-major [row=0..3, col=0..3]",
    )

    # Episode progress
    step_number: int = Field(default=0,  description="Current simulation timestep (0-indexed after reset)")
    max_steps:   int = Field(default=50, description="Total timesteps in this episode")

    # Global traffic metrics for this timestep
    total_congestion: int = Field(
        default=0, description="Sum of all queue lengths across the entire 4×4 grid",
    )
    avg_waiting_time: float = Field(
        default=0.0, description="Average vehicles waiting per intersection this step",
    )
    throughput_this_step: int = Field(
        default=0, description="Vehicles cleared through intersections this timestep",
    )
    cumulative_throughput: int = Field(
        default=0, description="Total vehicles cleared since episode start",
    )

    # Traffic shock event
    shock_active: bool = Field(
        default=False, description="Whether a traffic shock just fired at this step",
    )
    shock_row: Optional[int] = Field(
        default=None, description="Grid row of shock intersection (None if no shock)",
    )
    shock_col: Optional[int] = Field(
        default=None, description="Grid column of shock intersection (None if no shock)",
    )

    # Episode metadata
    task_type:   str = Field(default="easy", description="Difficulty: easy | medium | hard")
    scenario_id: str = Field(default="",     description="Unique ID for this episode")
