# tests/test_environment.py
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server.smartsignal_environment import (
    SmartSignalEnvironment,
    GRID_SIZE, N_INTERSECTIONS, MAX_QUEUE, MIN_GREEN_TIME, VEHICLES_PER_GREEN,
    SCENARIO_CONFIGS,
)
from models import TrafficSignalAction, TrafficSignalObservation

KEEP_ALL  = [0] * 16
SWITCH_ALL = [1] * 16


def _reset_action(phase_actions=None):
    return TrafficSignalAction(phase_actions=phase_actions or KEEP_ALL)


class TestReset:
    def setup_method(self):
        self.env = SmartSignalEnvironment()

    def test_reset_returns_observation(self):
        obs = self.env.reset(task_type="easy")
        assert obs is not None
        assert isinstance(obs, TrafficSignalObservation)

    def test_reset_done_is_false(self):
        obs = self.env.reset(task_type="easy")
        assert obs.done is False

    def test_reset_reward_is_none(self):
        obs = self.env.reset(task_type="easy")
        assert obs.reward is None

    def test_reset_step_number_is_zero(self):
        obs = self.env.reset(task_type="easy")
        assert obs.step_number == 0

    def test_reset_grid_has_16_intersections(self):
        obs = self.env.reset(task_type="easy")
        assert len(obs.grid) == N_INTERSECTIONS

    def test_reset_each_intersection_has_valid_coords(self):
        obs = self.env.reset(task_type="easy")
        for cell in obs.grid:
            assert 0 <= cell.row < GRID_SIZE
            assert 0 <= cell.col < GRID_SIZE

    def test_reset_easy_max_steps(self):
        obs = self.env.reset(task_type="easy")
        assert obs.max_steps == SCENARIO_CONFIGS["easy"]["max_steps"]

    def test_reset_medium_max_steps(self):
        obs = self.env.reset(task_type="medium")
        assert obs.max_steps == SCENARIO_CONFIGS["medium"]["max_steps"]

    def test_reset_hard_max_steps(self):
        obs = self.env.reset(task_type="hard")
        assert obs.max_steps == SCENARIO_CONFIGS["hard"]["max_steps"]

    def test_reset_invalid_task_type_defaults_to_easy(self):
        obs = self.env.reset(task_type="impossible")
        assert obs.task_type == "easy"
        assert obs.max_steps == SCENARIO_CONFIGS["easy"]["max_steps"]

    def test_reset_task_type_stored(self):
        for t in ["easy", "medium", "hard"]:
            obs = self.env.reset(task_type=t)
            assert obs.task_type == t

    def test_reset_scenario_id_prefix(self):
        assert self.env.reset(task_type="easy").scenario_id.startswith("E")
        assert self.env.reset(task_type="medium").scenario_id.startswith("M")
        assert self.env.reset(task_type="hard").scenario_id.startswith("H")

    def test_reset_queues_non_negative(self):
        obs = self.env.reset(task_type="easy", seed=42)
        for cell in obs.grid:
            assert cell.queue_north >= 0
            assert cell.queue_south >= 0
            assert cell.queue_east  >= 0
            assert cell.queue_west  >= 0

    def test_reset_phase_values_valid(self):
        obs = self.env.reset(task_type="easy")
        for cell in obs.grid:
            assert cell.current_phase in (0, 1)

    def test_reset_shock_inactive(self):
        obs = self.env.reset(task_type="hard")
        assert obs.shock_active is False

    def test_reset_seed_is_reproducible(self):
        obs1 = self.env.reset(task_type="medium", seed=7)
        obs2 = self.env.reset(task_type="medium", seed=7)
        q1 = [(c.queue_north, c.queue_south, c.queue_east, c.queue_west) for c in obs1.grid]
        q2 = [(c.queue_north, c.queue_south, c.queue_east, c.queue_west) for c in obs2.grid]
        assert q1 == q2

    def test_reset_different_seeds_differ(self):
        obs1 = self.env.reset(task_type="easy", seed=1)
        obs2 = self.env.reset(task_type="easy", seed=99)
        q1 = [c.total_queue for c in obs1.grid]
        q2 = [c.total_queue for c in obs2.grid]
        assert q1 != q2

    def test_reset_clears_done_state(self):
        self.env.reset(task_type="easy")
        # Run until done
        for _ in range(SCENARIO_CONFIGS["easy"]["max_steps"]):
            self.env.step(_reset_action())
        obs2 = self.env.reset(task_type="easy")
        assert obs2.done is False

    def test_reset_total_congestion_matches_sum(self):
        obs = self.env.reset(task_type="easy", seed=5)
        expected = sum(c.total_queue for c in obs.grid)
        assert obs.total_congestion == expected

    def test_reset_cumulative_throughput_is_zero(self):
        obs = self.env.reset(task_type="easy")
        assert obs.cumulative_throughput == 0

    def test_reset_throughput_this_step_is_zero(self):
        obs = self.env.reset(task_type="easy")
        assert obs.throughput_this_step == 0


class TestStep:
    def setup_method(self):
        self.env = SmartSignalEnvironment()

    def test_step_without_reset_raises(self):
        env = SmartSignalEnvironment()
        try:
            env.step(_reset_action())
            assert False, "Should have raised RuntimeError"
        except RuntimeError:
            pass

    def test_step_returns_observation(self):
        self.env.reset(task_type="easy")
        obs = self.env.step(_reset_action())
        assert isinstance(obs, TrafficSignalObservation)

    def test_step_increments_step_number(self):
        self.env.reset(task_type="easy")
        obs = self.env.step(_reset_action())
        assert obs.step_number == 1

    def test_step_multiple_increments(self):
        self.env.reset(task_type="easy")
        for i in range(1, 6):
            obs = self.env.step(_reset_action())
            assert obs.step_number == i

    def test_step_reward_not_none(self):
        self.env.reset(task_type="easy")
        obs = self.env.step(_reset_action())
        assert obs.reward is not None

    def test_step_done_false_before_max(self):
        self.env.reset(task_type="easy")
        obs = self.env.step(_reset_action())
        assert obs.done is False

    def test_step_done_true_at_max_steps(self):
        self.env.reset(task_type="easy")
        max_s = SCENARIO_CONFIGS["easy"]["max_steps"]
        obs = None
        for _ in range(max_s):
            obs = self.env.step(_reset_action())
        assert obs.done is True

    def test_step_after_done_raises(self):
        self.env.reset(task_type="easy")
        for _ in range(SCENARIO_CONFIGS["easy"]["max_steps"]):
            self.env.step(_reset_action())
        try:
            self.env.step(_reset_action())
            assert False, "Should have raised RuntimeError"
        except RuntimeError:
            pass

    def test_step_state_step_count_increments(self):
        self.env.reset(task_type="easy")
        self.env.step(_reset_action())
        assert self.env.state.step_count == 1

    def test_step_grid_still_has_16_cells(self):
        self.env.reset(task_type="easy")
        obs = self.env.step(_reset_action())
        assert len(obs.grid) == N_INTERSECTIONS

    def test_step_queues_non_negative(self):
        self.env.reset(task_type="easy", seed=0)
        for _ in range(5):
            obs = self.env.step(_reset_action())
            for cell in obs.grid:
                assert cell.queue_north >= 0
                assert cell.queue_south >= 0
                assert cell.queue_east  >= 0
                assert cell.queue_west  >= 0

    def test_step_queues_capped_at_max(self):
        self.env.reset(task_type="hard", seed=0)
        for _ in range(20):
            obs = self.env.step(_reset_action())
            for cell in obs.grid:
                assert cell.queue_north <= MAX_QUEUE
                assert cell.queue_south <= MAX_QUEUE
                assert cell.queue_east  <= MAX_QUEUE
                assert cell.queue_west  <= MAX_QUEUE

    def test_step_cumulative_throughput_non_decreasing(self):
        self.env.reset(task_type="easy")
        prev = 0
        for _ in range(10):
            obs = self.env.step(_reset_action())
            assert obs.cumulative_throughput >= prev
            prev = obs.cumulative_throughput

    def test_step_metadata_present(self):
        self.env.reset(task_type="easy")
        obs = self.env.step(_reset_action())
        assert hasattr(obs, "metadata")
        assert obs.metadata is not None

    def test_step_metadata_reward_components(self):
        self.env.reset(task_type="easy")
        obs = self.env.step(_reset_action())
        rc = obs.metadata["reward_components"]
        for key in ("queue_penalty", "neighbor_penalty", "flow_reward", "stability_penalty"):
            assert key in rc

    def test_step_metadata_progress_pct(self):
        self.env.reset(task_type="easy")
        obs = self.env.step(_reset_action())
        assert 0.0 <= obs.metadata["progress_pct"] <= 100.0

    def test_step_action_16_required(self):
        self.env.reset(task_type="easy")
        try:
            TrafficSignalAction(phase_actions=[0] * 15)  # wrong length
            assert False, "Should have failed validation"
        except Exception:
            pass

    def test_step_wrong_action_length_raises(self):
        self.env.reset(task_type="easy")
        try:
            TrafficSignalAction(phase_actions=[0] * 17)
            assert False, "Should have failed validation"
        except Exception:
            pass


class TestMultiStepEpisode:
    def setup_method(self):
        self.env = SmartSignalEnvironment()

    def test_full_easy_episode_terminates(self):
        self.env.reset(task_type="easy")
        max_s = SCENARIO_CONFIGS["easy"]["max_steps"]
        obs = None
        for _ in range(max_s):
            obs = self.env.step(_reset_action())
        assert obs.done is True
        assert obs.step_number == max_s

    def test_full_medium_episode_terminates(self):
        self.env.reset(task_type="medium")
        max_s = SCENARIO_CONFIGS["medium"]["max_steps"]
        for _ in range(max_s):
            obs = self.env.step(_reset_action())
        assert obs.done is True

    def test_hard_episode_does_not_terminate_early(self):
        self.env.reset(task_type="hard")
        max_s = SCENARIO_CONFIGS["hard"]["max_steps"]
        for i in range(max_s - 1):
            obs = self.env.step(_reset_action())
            assert obs.done is False, f"Terminated early at step {i+1}"

    def test_reset_allows_new_episode(self):
        self.env.reset(task_type="easy")
        for _ in range(SCENARIO_CONFIGS["easy"]["max_steps"]):
            self.env.step(_reset_action())
        # Second episode
        obs = self.env.reset(task_type="easy")
        assert obs.done is False
        obs2 = self.env.step(_reset_action())
        assert obs2.step_number == 1

    def test_throughput_positive_with_keep_all(self):
        self.env.reset(task_type="easy", seed=0)
        total = 0
        for _ in range(10):
            obs = self.env.step(_reset_action())
            total += obs.throughput_this_step
        assert total > 0   # keeping phase still clears green-lane vehicles
