---
title: SmartSignal++
emoji: 🚦
colorFrom: green
colorTo: indigo
sdk: docker
pinned: false
app_port: 7860
tags:
  - openenv
  - reinforcement-learning
  - traffic
  - grpo
  - multi-agent
---

# SmartSignal++ — Multi-Agent Traffic Signal Control with GRPO

**OpenEnv Hackathon submission** · [Live Demo](https://huggingface.co/spaces/sachan13harshit/smartsignal) · [Training Notebook (Colab)](https://colab.research.google.com/drive/16CK5Mi3AKqZ1lf8xPgh_UJKF-YfQcObQ?usp=sharing) · [Trained Model](https://huggingface.co/sachan13harshit/smartsignal-grpo-qwen2.5-1.5b) · [Blog Post](https://huggingface.co/blog/sachan13harshit/smartsignal-grpo)

A 4×4 grid of 16 traffic intersections. An LLM observes the city, decides which signals to switch, watches the result, and adapts — 3 decision points per episode, real consequences between them.

---

## What the Agent Does

Every 50 simulation steps the LLM:

1. **Observes** all 16 intersections — queue lengths (N/S/E/W), current phase, neighbor pressure
2. **Decides** which intersections to switch via `control("3,7,12")` tool call
3. **Sees the result** — updated grid state after vehicles clear
4. Repeats **3 times** per 150-step episode

The agent's action at checkpoint 1 changes the state it sees at checkpoint 2.

---

## Environment

### Grid Layout

```
(0,0)──(0,1)──(0,2)──(0,3)
  │      │      │      │
(1,0)──(1,1)──(1,2)──(1,3)
  │      │      │      │
(2,0)──(2,1)──(2,2)──(2,3)
  │      │      │      │
(3,0)──(3,1)──(3,2)──(3,3)
```

Each intersection has index 0–15 (`row × 4 + col`). At every step, the agent submits a list of 16 binary actions — `1` = request phase switch, `0` = hold.

### Phase Mechanics

Each intersection alternates between two phases:
- **NS↕** — North/South vehicles move, East/West queue
- **EW↔** — East/West vehicles move, North/South queue

A switch only executes if `phase_timer ≥ MIN_GREEN_TIME (4)` — preventing rapid oscillation.

### Observation (per intersection)

| Field | Description |
|---|---|
| `queue_north/south/east/west` | Vehicles waiting in each direction |
| `current_phase` | 0 = NS active, 1 = EW active |
| `neighbor_pressure` | Avg queue of adjacent intersections |
| `*` marker | Blocked direction has 4+ more vehicles than active |

### Reward / Score

```
score = cumulative_throughput / (initial_queue + total_arrivals)
```

Clipped to `[0.01, 0.99]`. A score of 0.99 means nearly every vehicle that entered the grid was cleared.

### Difficulty Levels

| Task | Arrival rate λ | Steps | Shock event |
|---|---|---|---|
| easy | 0.3 veh/step/dir | 50 | — |
| medium | 0.5 | 100 | — |
| hard | 0.7 | 150 | +20 veh surge at step 60 |
| *stress* | *1.1* | *150* | *+20 veh surge* |

*Stress is training-only. At λ=1.1, arrivals (70.4/step) outpace what the grid can dispatch (33.6/step) — queues build faster than they clear, so switching decisions actually matter.*

---

## GRPO Training

### Why standard scenarios don't work for training

At λ=0.3–0.7, capacity exceeds arrivals. Every switching strategy — fixed timer, greedy, random — scores ~0.97–0.99. GRPO sees zero reward variance across rollouts → zero gradient.

### The stress scenario fix

At λ=1.1, arrivals exceed capacity. Decisions matter:

| Control policy | Avg score (stress, 3 checkpoints) |
|---|---|
| Never switch | 0.58 |
| Random switches | **0.680** ← pre-training LLM |
| Smart heuristic | **0.803** ← training target |
| **Gap** | **+0.123** — real GRPO gradient |

### Training Setup

- **Model**: Qwen2.5-1.5B-Instruct + BitsAndBytes 4-bit + LoRA (r=16)
- **Framework**: HF TRL `GRPOTrainer` with `environment_factory` (multi-step tool-calling)
- **Pattern**: `environment_factory=SmartSignalToolEnv` — TRL creates one env per rollout, runs the LLM tool-calling loop, then scores via `reward_func(environments)`
- **Dataset**: 40 episodes — 10 easy + 10 medium + 20 stress (curriculum)
- **Generations**: 4 rollouts per prompt, GRPO ranks them by score
- **Runtime**: ~45 min on T4 GPU

> **Note on Unsloth**: Unsloth patches TRL's GRPOTrainer and removes `environment_factory` support. This project uses standard HF TRL + BitsAndBytes instead.

### Results

| | Before GRPO | After GRPO | Smart target |
|---|---|---|---|
| Stress avg | ~0.68 | ~0.80 | 0.803 |
| Standard eval (easy/med/hard) | ~0.73 | ~0.80+ | — |

![GRPO reward curve](grpo_results.png)

---

## Inference (Hackathon Grader)

The agent is called **3× per episode** at checkpoints (every `max_steps // 3` steps). At each checkpoint it receives the current grid state and outputs which intersections to switch.

```bash
export HF_TOKEN=your_token
export MODEL_NAME=sachan13harshit/smartsignal-grpo-qwen2.5-1.5b
python inference.py
```

**Baseline scores (untrained Qwen2.5-72B, 3 checkpoints):**

| Task | Avg Score |
|---|---|
| easy | 0.7249 |
| medium | 0.7797 |
| hard | 0.8164 |
| **overall** | **0.7737** |

---

## Key Design Decisions

**Neighbor pressure term**: `blocked + 0.3 × neighbor_pressure > active × 1.3 + 6`
Prevents cascade congestion — switching one intersection early reduces the pressure that would spread to adjacent intersections.

**3 checkpoints not 150**: Calling the LLM every step would be 150 API calls/episode. 3 checkpoints = 27 calls for 9 evaluation episodes, staying within practical inference budgets while still demonstrating multi-step reasoning.

**Stress-only training**: Training on easy/medium is wasteful (reward saturated). Training exclusively on stress episodes means every GRPO update sees meaningful reward differences between rollouts.

---

## Files

```
smartsignal/
├── inference.py                     ← Hackathon grader entry point (multi-step, 3 checkpoints)
├── SmartSignal_GRPO_Training.ipynb  ← GRPO training notebook (run in Colab T4)
├── models.py                        ← TrafficSignalAction, TrafficSignalObservation
├── openenv.yaml                     ← OpenEnv spec
└── server/
    ├── app.py                       ← FastAPI server
    └── smartsignal_environment.py   ← Core environment (16 intersections, scoring, shock)
```

---

## Quick Start

```bash
# Run the environment server
pip install -e .
uvicorn server.app:app --host 0.0.0.0 --port 7860

# Run inference against it
export HF_TOKEN=hf_...
python inference.py
```

---

## Links

| Resource | URL |
|---|---|
| Live Demo (HF Space) | https://huggingface.co/spaces/sachan13harshit/smartsignal |
| Trained Model | https://huggingface.co/sachan13harshit/smartsignal-grpo-qwen2.5-1.5b |
| Training Notebook | `SmartSignal_GRPO_Training.ipynb` (open in Colab) |
| Blog Post | https://huggingface.co/blog/sachan13harshit/smartsignal-grpo |
