"""
SmartSignal++ — Decentralized Multi-Agent Traffic Signal Control Environment.

Architecture:
  - 4×4 grid = 16 intersections, each an autonomous agent
  - Partial observability: each agent sees local queues + compressed neighbor pressure
  - Shared policy across all agents (parameter sharing for GRPO/TRL training)
  - Discrete timestep simulation with Poisson vehicle arrivals

Difficulty levels:
  easy   — low arrival rate (λ=0.3 veh/step/lane), 50 steps, no disruptions
  medium — moderate rate   (λ=0.5), 100 steps, directional traffic bias
  hard   — high rate       (λ=0.7), 150 steps, directional bias + traffic shock at step 60

Reward (per step, global — multiple independent signals to prevent hacking):
  r_queue     = -sum(all queues) * 0.5          # penalise congestion
  r_neighbor  = -sum(neighbor_pressures) * 0.3  # penalise cascading effects
  r_flow      = +throughput_this_step * 1.0     # reward vehicle clearance
  r_stability = -num_switches * 0.1             # penalise erratic switching
  reward      = (r_queue + r_neighbor + r_flow + r_stability) / max(1, total_vehicles)

Anti-hacking safeguards:
  - MIN_GREEN_TIME (2 steps): prevents oscillation exploit
  - MAX_QUEUE (50): caps queue to prevent reward explosion
  - Normalized reward: stable gradient regardless of traffic density
  - Four independent reward components: hard to game all simultaneously
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import IntersectionState, TrafficSignalAction, TrafficSignalObservation
except (ImportError, ModuleNotFoundError):
    from models import IntersectionState, TrafficSignalAction, TrafficSignalObservation


# ── Constants ────────────────────────────────────────────────────────────────

GRID_SIZE        = 4    # 4×4 grid
N_INTERSECTIONS  = GRID_SIZE * GRID_SIZE   # 16
VEHICLES_PER_GREEN = 3  # vehicles discharged per green phase per timestep
MAX_QUEUE        = 50   # clip to prevent instability
MIN_GREEN_TIME   = 4    # minimum steps before phase switch is allowed

# Direction indices inside self._queues[row][col]
NORTH, SOUTH, EAST, WEST = 0, 1, 2, 3

SCENARIO_CONFIGS: Dict[str, Dict] = {
    "easy": {
        "arrival_rate":  0.3,
        "max_steps":     50,
        "shock":         False,
        "shock_step":    None,
        "shock_amount":  0,
        "directional_bias": False,
    },
    "medium": {
        "arrival_rate":  0.5,
        "max_steps":     100,
        "shock":         False,
        "shock_step":    None,
        "shock_amount":  0,
        "directional_bias": True,   # uneven N-S vs E-W demand
    },
    "hard": {
        "arrival_rate":  0.7,
        "max_steps":     150,
        "shock":         True,
        "shock_step":    60,        # sudden surge at step 60
        "shock_amount":  20,        # vehicles injected at shock intersection
        "directional_bias": True,
    },
}


# ── Poisson sampler (stdlib-only, no numpy needed) ───────────────────────────

def _poisson(rate: float, rng: random.Random) -> int:
    """Exact Poisson sample for small rates using Knuth's algorithm."""
    L = math.exp(-rate)
    k, p = 0, 1.0
    while p > L:
        p *= rng.random()
        k += 1
    return k - 1


# ── Environment ───────────────────────────────────────────────────────────────

class SmartSignalEnvironment(Environment):
    """
    Decentralized Multi-Agent Traffic Signal Control — OpenEnv Environment.

    Each episode simulates a 4×4 grid of traffic intersections for up to
    max_steps timesteps. At every step the agent (LLM / RL policy) submits
    a binary phase decision for all 16 intersections, the simulation advances,
    and a shaped reward is returned.

    Usage:
        obs  = env.reset(task_type="easy")          # or "medium" / "hard"
        obs  = env.step(TrafficSignalAction(phase_actions=[0]*16))
        ...  # repeat until obs.done
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self) -> None:
        super().__init__()
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._done  = False
        self._initialized = False

        # Grid state — initialised by reset()
        # _queues[row][col] = [N, S, E, W] queue lengths
        self._queues:       List[List[List[int]]] = []
        self._phases:       List[List[int]]       = []   # 0=NS green, 1=EW green
        self._phase_timers: List[List[int]]       = []   # steps in current phase

        # Episode config
        self._task_type    = "easy"
        self._max_steps    = 50
        self._arrival_rate = 0.3
        self._dir_bias     = False
        self._shock_step: Optional[int] = None
        self._shock_amount = 0
        self._shock_triggered = False
        self._shock_row:  Optional[int] = None
        self._shock_col:  Optional[int] = None

        # Episode metrics
        self._step_number           = 0
        self._cumulative_throughput = 0
        self._total_arrivals        = 0   # tracks every vehicle that enters the grid
        self._initial_queue         = 0   # total queue at episode start
        self._scenario_id           = ""
        self._rng                   = random.Random()

    # ── reset ─────────────────────────────────────────────────────────────────

    def reset(
        self,
        seed:       Optional[int] = None,
        episode_id: Optional[str] = None,
        task_type:  str = "easy",
        **kwargs:   Any,
    ) -> TrafficSignalObservation:
        """
        Initialise a new traffic simulation episode.

        Args:
            seed:       Random seed (None = random). Fixes vehicle arrivals for reproducibility.
            episode_id: Optional explicit episode ID.
            task_type:  Scenario difficulty — "easy" | "medium" | "hard".

        Returns:
            Initial observation (done=False, reward=None).
        """
        cfg = SCENARIO_CONFIGS.get(task_type, SCENARIO_CONFIGS["easy"])
        self._task_type    = task_type if task_type in SCENARIO_CONFIGS else "easy"
        self._max_steps    = cfg["max_steps"]
        self._arrival_rate = cfg["arrival_rate"]
        self._dir_bias     = cfg["directional_bias"]
        self._shock_step   = cfg["shock_step"]
        self._shock_amount = cfg["shock_amount"]

        self._done              = False
        self._initialized       = True
        self._shock_triggered   = False
        self._shock_row         = None
        self._shock_col         = None
        self._step_number       = 0
        self._cumulative_throughput = 0
        self._total_arrivals    = 0
        self._scenario_id       = f"{self._task_type.upper()[:1]}-{str(uuid4())[:8].upper()}"

        self._rng = random.Random(seed) if seed is not None else random.Random()
        self._state = State(episode_id=episode_id or str(uuid4()), step_count=0)

        # Initialise queues with small random starting values
        self._queues = [
            [[self._rng.randint(0, 3) for _ in range(4)] for _ in range(GRID_SIZE)]
            for _ in range(GRID_SIZE)
        ]
        # Capture initial queue so score formula accounts for pre-existing vehicles
        self._initial_queue = sum(
            self._queues[r][c][d]
            for r in range(GRID_SIZE)
            for c in range(GRID_SIZE)
            for d in range(4)
        )
        # Stagger initial phases so the grid starts with mixed signal states
        self._phases = [
            [(row + col) % 2 for col in range(GRID_SIZE)]
            for row in range(GRID_SIZE)
        ]
        self._phase_timers = [
            [self._rng.randint(0, 4) for _ in range(GRID_SIZE)]
            for _ in range(GRID_SIZE)
        ]

        return self._make_observation(reward=None, throughput=0)

    # ── step ──────────────────────────────────────────────────────────────────

    def step(
        self,
        action:    TrafficSignalAction,
        timeout_s: Optional[float] = None,
        **kwargs:  Any,
    ) -> TrafficSignalObservation:
        """
        Advance the simulation one timestep.

        Args:
            action: Phase decisions for all 16 intersections.

        Returns:
            New observation with reward signal. done=True at max_steps.
        """
        if not self._initialized:
            raise RuntimeError("Call reset() before step().")
        if self._done:
            raise RuntimeError("Episode finished. Call reset() to start a new one.")

        self._state.step_count += 1
        self._step_number      += 1

        # 1. Apply phase actions ───────────────────────────────────────────────
        num_switches = 0
        for row in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                idx = row * GRID_SIZE + col
                if (
                    action.phase_actions[idx] == 1
                    and self._phase_timers[row][col] >= MIN_GREEN_TIME
                ):
                    self._phases[row][col]      = 1 - self._phases[row][col]
                    self._phase_timers[row][col] = 0
                    num_switches += 1
                else:
                    self._phase_timers[row][col] += 1

        # 2. Discharge vehicles on green lanes ─────────────────────────────────
        throughput = 0
        for row in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                if self._phases[row][col] == 0:   # North-South green
                    dn = min(self._queues[row][col][NORTH], VEHICLES_PER_GREEN)
                    ds = min(self._queues[row][col][SOUTH], VEHICLES_PER_GREEN)
                    self._queues[row][col][NORTH] -= dn
                    self._queues[row][col][SOUTH] -= ds
                    throughput += dn + ds
                else:                              # East-West green
                    de = min(self._queues[row][col][EAST], VEHICLES_PER_GREEN)
                    dw = min(self._queues[row][col][WEST], VEHICLES_PER_GREEN)
                    self._queues[row][col][EAST] -= de
                    self._queues[row][col][WEST] -= dw
                    throughput += de + dw

        # 3. Spawn new vehicles (Poisson arrivals) ─────────────────────────────
        step_arrivals = 0
        for row in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                for d in range(4):
                    rate = self._arrival_rate
                    if self._dir_bias:
                        # Even-indexed cells have NS bias; odd have EW bias
                        if (row + col) % 2 == 0:
                            rate *= (1.5 if d < 2 else 0.6)   # N/S heavy
                        else:
                            rate *= (0.6 if d < 2 else 1.5)   # E/W heavy
                    arrivals = _poisson(rate, self._rng)
                    step_arrivals += arrivals
                    self._queues[row][col][d] = min(
                        self._queues[row][col][d] + arrivals, MAX_QUEUE
                    )
        self._total_arrivals += step_arrivals

        # 4. Traffic shock event ───────────────────────────────────────────────
        shock_active = False
        if (
            self._shock_step is not None
            and self._step_number == self._shock_step
            and not self._shock_triggered
        ):
            self._shock_row     = self._rng.randint(0, GRID_SIZE - 1)
            self._shock_col     = self._rng.randint(0, GRID_SIZE - 1)
            for d in range(4):
                self._queues[self._shock_row][self._shock_col][d] = min(
                    self._queues[self._shock_row][self._shock_col][d] + self._shock_amount,
                    MAX_QUEUE,
                )
            self._shock_triggered = True
            shock_active = True
        elif (
            self._shock_triggered
            and self._step_number <= (self._shock_step or 0) + 5
        ):
            shock_active = True   # shock visible for 5 steps after trigger

        # 5. Compute metrics ───────────────────────────────────────────────────
        self._cumulative_throughput += throughput
        neighbor_pressures           = self._compute_neighbor_pressures()

        total_queue = sum(
            self._queues[r][c][d]
            for r in range(GRID_SIZE)
            for c in range(GRID_SIZE)
            for d in range(4)
        )
        total_neighbor_pressure = sum(
            neighbor_pressures[r][c]
            for r in range(GRID_SIZE)
            for c in range(GRID_SIZE)
        )

        # 6. Multi-component reward (4 independent signals) ────────────────────
        total_vehicles = max(1, total_queue + throughput)
        r_queue     = -total_queue               * 0.5
        r_neighbor  = -total_neighbor_pressure   * 0.3
        r_flow      =  throughput                * 1.0
        r_stability = -num_switches              * 0.4   # raised: penalise erratic switching
        raw_reward  = (r_queue + r_neighbor + r_flow + r_stability) / total_vehicles
        # Sigmoid maps any real value to (0, 1) — guaranteed range
        reward      = round(1.0 / (1.0 + math.exp(-raw_reward)), 4)

        # 7. Episode score [0, 1]
        # = vehicles cleared / total vehicles that entered (initial + arrivals)
        # Smart policy clears more vehicles relative to what arrived → higher score
        # Dumb policy (keep_all / switch_all) leaves more uncleared → lower score
        total_vehicles_in = max(1, self._initial_queue + self._total_arrivals)
        score = round(
            max(0.01, min(0.99,
                self._cumulative_throughput / total_vehicles_in
            )), 4
        )

        # 8. Termination ───────────────────────────────────────────────────────
        self._done = self._step_number >= self._max_steps

        obs = self._make_observation(
            reward=reward,
            throughput=throughput,
            neighbor_pressures=neighbor_pressures,
            shock_active=shock_active,
        )
        obs.metadata = {
            "reward_components": {
                "queue_penalty":    round(r_queue, 3),
                "neighbor_penalty": round(r_neighbor, 3),
                "flow_reward":      round(r_flow, 3),
                "stability_penalty":round(r_stability, 3),
            },
            "num_switches":            num_switches,
            "total_queue":             total_queue,
            "total_neighbor_pressure": round(total_neighbor_pressure, 2),
            "throughput_this_step":    throughput,
            "cumulative_throughput":   self._cumulative_throughput,
            "raw_reward":              round(raw_reward, 4),
            "normalized_reward":       reward,
            "score":                   score,
            "shock_active":            shock_active,
            "shock_location":          [self._shock_row, self._shock_col] if self._shock_triggered else None,
            "step":                    self._step_number,
            "max_steps":               self._max_steps,
            "progress_pct":            round(100 * self._step_number / self._max_steps, 1),
        }
        return obs

    # ── state ─────────────────────────────────────────────────────────────────

    @property
    def state(self) -> State:
        return self._state

    # ── internal helpers ──────────────────────────────────────────────────────

    def _compute_neighbor_pressures(self) -> List[List[float]]:
        """
        For each intersection, compute the average total queue of its
        immediately adjacent neighbors (up to 4, edge-clipped).
        This is the 'compressed coordination signal' — minimal communication
        that enables emergent coordination without full state sharing.
        """
        pressures: List[List[float]] = [[0.0] * GRID_SIZE for _ in range(GRID_SIZE)]
        for row in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                neighbors: List[int] = []
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = row + dr, col + dc
                    if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
                        neighbors.append(sum(self._queues[nr][nc]))
                pressures[row][col] = (
                    sum(neighbors) / len(neighbors) if neighbors else 0.0
                )
        return pressures

    def _make_observation(
        self,
        reward:             Optional[float],
        throughput:         int,
        neighbor_pressures: Optional[List[List[float]]] = None,
        shock_active:       bool = False,
    ) -> TrafficSignalObservation:
        if neighbor_pressures is None:
            neighbor_pressures = self._compute_neighbor_pressures()

        total_queue = sum(
            self._queues[r][c][d]
            for r in range(GRID_SIZE)
            for c in range(GRID_SIZE)
            for d in range(4)
        )

        grid = []
        for row in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                q = self._queues[row][col]
                grid.append(IntersectionState(
                    row=row,
                    col=col,
                    queue_north=q[NORTH],
                    queue_south=q[SOUTH],
                    queue_east=q[EAST],
                    queue_west=q[WEST],
                    current_phase=self._phases[row][col],
                    neighbor_pressure=round(neighbor_pressures[row][col], 2),
                    phase_timer=self._phase_timers[row][col],
                    total_queue=sum(q),
                ))

        return TrafficSignalObservation(
            grid=grid,
            step_number=self._step_number,
            max_steps=self._max_steps,
            total_congestion=total_queue,
            avg_waiting_time=round(total_queue / N_INTERSECTIONS, 2),
            throughput_this_step=throughput,
            cumulative_throughput=self._cumulative_throughput,
            shock_active=shock_active,
            shock_row=self._shock_row if shock_active else None,
            shock_col=self._shock_col if shock_active else None,
            task_type=self._task_type,
            scenario_id=self._scenario_id,
            done=self._done,
            reward=reward,
        )
