# tests/test_scoring.py
"""
Tests for SmartSignal++ reward computation.

Reward formula (per step, global):
  r_queue     = -total_queue       * 0.5
  r_neighbor  = -neighbor_pressure * 0.3
  r_flow      =  throughput        * 1.0
  r_stability = -num_switches      * 0.1
  raw_reward  = (r_queue + r_neighbor + r_flow + r_stability) / max(1, total_vehicles)
  reward      = sigmoid(raw_reward)  →  guaranteed in (0, 1)

  score (episode-level) = cumulative_throughput / (cumulative_throughput + total_queue)
                        → throughput efficiency, clipped to [0.01, 0.99]
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server.smartsignal_environment import SmartSignalEnvironment, SCENARIO_CONFIGS
from models import TrafficSignalAction

KEEP_ALL   = [0] * 16
SWITCH_ALL = [1] * 16


def _run_step(task_type="easy", seed=0, phase_actions=None):
    env = SmartSignalEnvironment()
    env.reset(task_type=task_type, seed=seed)
    action = TrafficSignalAction(phase_actions=phase_actions or KEEP_ALL)
    return env.step(action)


class TestRewardComponents:
    """Validate individual reward component signs and relative magnitudes."""

    def test_reward_is_float(self):
        obs = _run_step()
        assert isinstance(obs.reward, float)

    def test_reward_in_0_1(self):
        obs = _run_step()
        assert 0.0 < obs.reward < 1.0

    def test_queue_penalty_is_non_positive(self):
        obs = _run_step()
        rc = obs.metadata["reward_components"]
        assert rc["queue_penalty"] <= 0.0

    def test_neighbor_penalty_is_non_positive(self):
        obs = _run_step()
        rc = obs.metadata["reward_components"]
        assert rc["neighbor_penalty"] <= 0.0

    def test_flow_reward_is_non_negative(self):
        obs = _run_step(seed=1)
        rc = obs.metadata["reward_components"]
        assert rc["flow_reward"] >= 0.0

    def test_stability_penalty_is_non_positive(self):
        obs = _run_step(phase_actions=KEEP_ALL)
        rc = obs.metadata["reward_components"]
        assert rc["stability_penalty"] <= 0.0

    def test_no_switches_zero_stability_penalty(self):
        obs = _run_step(phase_actions=KEEP_ALL)
        rc = obs.metadata["reward_components"]
        assert rc["stability_penalty"] == 0.0

    def test_switch_actions_produce_negative_stability(self):
        env = SmartSignalEnvironment()
        env.reset(task_type="easy", seed=0)
        for _ in range(5):
            env.step(TrafficSignalAction(phase_actions=KEEP_ALL))
        obs = env.step(TrafficSignalAction(phase_actions=SWITCH_ALL))
        rc = obs.metadata["reward_components"]
        assert rc["stability_penalty"] < 0.0

    def test_reward_equals_sigmoid_of_raw_reward(self):
        import math
        obs = _run_step(seed=3)
        raw = obs.metadata["raw_reward"]
        expected = round(1.0 / (1.0 + math.exp(-raw)), 4)
        assert abs(obs.reward - expected) < 1e-6

    def test_reward_equals_normalized_reward_in_metadata(self):
        obs = _run_step(seed=2)
        assert obs.reward == obs.metadata["normalized_reward"]

    def test_queue_penalty_proportional_to_queue(self):
        # Hard scenario has higher arrival rate → bigger queue → bigger penalty magnitude
        obs_easy = _run_step(task_type="easy", seed=0)
        obs_hard = _run_step(task_type="hard",  seed=0)
        # Compare magnitudes over 10 steps
        env_easy = SmartSignalEnvironment()
        env_hard = SmartSignalEnvironment()
        env_easy.reset(task_type="easy", seed=0)
        env_hard.reset(task_type="hard", seed=0)
        easy_q = 0
        hard_q = 0
        for _ in range(10):
            env_easy.step(TrafficSignalAction(phase_actions=KEEP_ALL))
            hard_obs = env_hard.step(TrafficSignalAction(phase_actions=KEEP_ALL))
        easy_obs = env_easy.step(TrafficSignalAction(phase_actions=KEEP_ALL))
        hard_obs = env_hard.step(TrafficSignalAction(phase_actions=KEEP_ALL))
        # Hard difficulty should accumulate more congestion over time
        assert hard_obs.total_congestion >= easy_obs.total_congestion


class TestRewardSigns:
    """Verify reward is always in (0, 1) via sigmoid."""

    def test_reward_always_between_0_and_1(self):
        env = SmartSignalEnvironment()
        env.reset(task_type="hard", seed=0)
        for _ in range(20):
            obs = env.step(TrafficSignalAction(phase_actions=KEEP_ALL))
            assert 0.0 < obs.reward < 1.0, f"reward={obs.reward} out of (0,1)"

    def test_reward_finite(self):
        import math
        obs = _run_step(seed=7)
        assert math.isfinite(obs.reward)

    def test_reward_stable_across_traffic_densities(self):
        """Sigmoid keeps reward in (0,1) regardless of traffic density."""
        for task_type in ["easy", "medium", "hard"]:
            obs = _run_step(task_type=task_type, seed=0)
            assert 0.0 < obs.reward < 1.0, f"{task_type} reward={obs.reward}"


class TestMetadataFields:
    def test_metadata_keys_present(self):
        obs = _run_step()
        required = {
            "reward_components", "num_switches", "total_queue",
            "total_neighbor_pressure", "throughput_this_step",
            "cumulative_throughput", "normalized_reward", "shock_active",
            "shock_location", "step", "max_steps", "progress_pct",
        }
        for k in required:
            assert k in obs.metadata, f"Missing metadata key: {k}"

    def test_num_switches_non_negative(self):
        obs = _run_step()
        assert obs.metadata["num_switches"] >= 0

    def test_total_queue_non_negative(self):
        obs = _run_step()
        assert obs.metadata["total_queue"] >= 0

    def test_progress_pct_range(self):
        obs = _run_step()
        assert 0.0 < obs.metadata["progress_pct"] <= 100.0

    def test_shock_location_none_before_shock(self):
        obs = _run_step(task_type="hard")
        # Step 1 is before shock_step=60
        assert obs.metadata["shock_location"] is None

    def test_cumulative_throughput_matches_observation(self):
        obs = _run_step()
        assert obs.metadata["cumulative_throughput"] == obs.cumulative_throughput


class TestCumulativeReward:
    def test_cumulative_throughput_grows_over_episode(self):
        env = SmartSignalEnvironment()
        env.reset(task_type="easy", seed=0)
        prev = 0
        for _ in range(15):
            obs = env.step(TrafficSignalAction(phase_actions=KEEP_ALL))
            assert obs.cumulative_throughput >= prev
            prev = obs.cumulative_throughput
        assert prev > 0

    def test_step_throughput_sums_to_cumulative(self):
        env = SmartSignalEnvironment()
        env.reset(task_type="easy", seed=42)
        running = 0
        for _ in range(10):
            obs = env.step(TrafficSignalAction(phase_actions=KEEP_ALL))
            running += obs.throughput_this_step
        assert running == obs.cumulative_throughput
