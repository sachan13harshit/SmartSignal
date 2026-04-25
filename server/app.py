"""
FastAPI application for SmartSignal++ — Decentralized Multi-Agent Traffic Signal Control.

Standard OpenEnv endpoints:
  POST /reset   — Initialise a new traffic episode
  POST /step    — Submit phase decisions for all 16 intersections
  GET  /state   — Internal episode state
  GET  /schema  — Action/observation schemas
  GET  /health  — Health check
  WS   /ws      — WebSocket for persistent sessions

Demo UI:
  GET  /demo           — Interactive 4×4 grid visualisation
  POST /demo/reset     — Reset the demo environment
  POST /demo/step      — Advance one step with a chosen strategy
  POST /demo/simulate  — Run a full trajectory and return all frames
"""

from typing import List, Optional

from fastapi import Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

try:
    from openenv.core.env_server.http_server import create_app
except Exception as e:
    raise ImportError("openenv-core is required. pip install openenv-core") from e

try:
    from ..models import TrafficSignalAction, TrafficSignalObservation
    from .smartsignal_environment import SmartSignalEnvironment
except (ImportError, ModuleNotFoundError):
    from models import TrafficSignalAction, TrafficSignalObservation
    from server.smartsignal_environment import SmartSignalEnvironment


app = create_app(
    SmartSignalEnvironment,
    TrafficSignalAction,
    TrafficSignalObservation,
    env_name="smartsignal",
    max_concurrent_envs=64,
)

# ── Shared demo environment (stateful, for /demo UI only) ─────────────────────
_demo_env = SmartSignalEnvironment()
_last_obs: Optional[TrafficSignalObservation] = None


# ── Strategy computers ────────────────────────────────────────────────────────

def _fixed_timer_actions(grid, step_number: int, timer_threshold: int = 5) -> List[int]:
    """Switch phase every timer_threshold steps regardless of queues."""
    return [1 if (step_number % timer_threshold == 0) else 0 for _ in grid]


def _greedy_actions(grid) -> List[int]:
    """Switch if the blocked direction has strictly more vehicles than the green direction."""
    actions = []
    for cell in grid:
        if cell.current_phase == 0:   # NS green — consider EW queues
            blocked = cell.queue_east + cell.queue_west
            active  = cell.queue_north + cell.queue_south
        else:                          # EW green — consider NS queues
            blocked = cell.queue_north + cell.queue_south
            active  = cell.queue_east + cell.queue_west
        actions.append(1 if blocked > active + 2 else 0)
    return actions


def _smart_actions(grid) -> List[int]:
    """Neighbor-aware: switch if congestion pressure exceeds threshold."""
    actions = []
    for cell in grid:
        if cell.current_phase == 0:
            blocked = cell.queue_east + cell.queue_west
            active  = cell.queue_north + cell.queue_south
        else:
            blocked = cell.queue_north + cell.queue_south
            active  = cell.queue_east + cell.queue_west
        pressure_adj = blocked + 0.3 * cell.neighbor_pressure
        actions.append(1 if pressure_adj > active * 1.3 + 6 else 0)
    return actions


def _compute_actions(strategy: str, grid, step_number: int) -> List[int]:
    if strategy == "fixed":
        return _fixed_timer_actions(grid, step_number)
    elif strategy == "greedy":
        return _greedy_actions(grid)
    else:
        return _smart_actions(grid)


# ── Demo request/response models ──────────────────────────────────────────────

class DemoResetRequest(BaseModel):
    task_type: str = "easy"
    seed:      Optional[int] = None


class DemoStepRequest(BaseModel):
    strategy: str = "smart"   # "fixed" | "greedy" | "smart"


class DemoSimulateRequest(BaseModel):
    task_type: str = "easy"
    strategy:  str = "smart"
    seed:      Optional[int] = 42


# ── Demo endpoints ────────────────────────────────────────────────────────────

@app.post("/demo/reset")
async def demo_reset(req: DemoResetRequest):
    global _last_obs
    _last_obs = _demo_env.reset(task_type=req.task_type, seed=req.seed)
    return JSONResponse(_last_obs.model_dump())


@app.post("/demo/step")
async def demo_step(req: DemoStepRequest):
    global _last_obs
    if _last_obs is None:
        return JSONResponse({"error": "Call /demo/reset first."}, status_code=400)
    if _last_obs.done:
        return JSONResponse({"error": "Episode finished. Call /demo/reset to start a new one."}, status_code=400)

    actions = _compute_actions(req.strategy, _last_obs.grid, _last_obs.step_number)
    action  = TrafficSignalAction(phase_actions=actions)
    obs     = _demo_env.step(action)
    _last_obs = obs

    return JSONResponse({
        "observation": obs.model_dump(),
        "actions":     actions,
        "reward":      obs.reward,
        "done":        obs.done,
    })


@app.post("/demo/simulate")
async def demo_simulate(req: DemoSimulateRequest):
    """Run a complete episode and return all frames for front-end animation."""
    env = SmartSignalEnvironment()
    obs = env.reset(task_type=req.task_type, seed=req.seed)

    frames = []
    cumulative_reward = 0.0

    while not obs.done:
        actions = _compute_actions(req.strategy, obs.grid, obs.step_number)
        action  = TrafficSignalAction(phase_actions=actions)
        obs     = env.step(action)
        if obs.reward is not None:
            cumulative_reward += obs.reward
        frames.append({
            "step":               obs.step_number,
            "grid":               [cell.model_dump() for cell in obs.grid],
            "total_congestion":   obs.total_congestion,
            "throughput":         obs.throughput_this_step,
            "cumulative_throughput": obs.cumulative_throughput,
            "reward":             round(obs.reward or 0, 4),
            "cumulative_reward":  round(cumulative_reward, 4),
            "shock_active":       obs.shock_active,
            "shock_row":          obs.shock_row,
            "shock_col":          obs.shock_col,
            "actions":            actions,
            "done":               obs.done,
            "metadata":           getattr(obs, "metadata", {}),
        })

    return JSONResponse({
        "task_type":             req.task_type,
        "strategy":              req.strategy,
        "total_steps":           len(frames),
        "final_cumulative_reward": round(cumulative_reward, 4),
        "final_throughput":      obs.cumulative_throughput,
        "frames":                frames,
    })


# ── Demo UI ───────────────────────────────────────────────────────────────────

_DEMO_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SmartSignal++ — Traffic Control Demo</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#0f0f1a;color:#e0e0f0;min-height:100vh}
.header{background:linear-gradient(135deg,#1a1a2e,#16213e);padding:16px 32px;display:flex;align-items:center;gap:14px;border-bottom:1px solid #2a2a4a}
.header h1{font-size:1.35rem;font-weight:700;background:linear-gradient(90deg,#64b5f6,#81c784);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.badge{background:#2196f3;color:#fff;font-size:.68rem;padding:3px 10px;border-radius:12px;font-weight:700;letter-spacing:.5px}
.layout{display:grid;grid-template-columns:auto 1fr;gap:20px;padding:20px;max-width:1300px;margin:0 auto}
.sidebar{width:260px}
.card{background:#1a1a2e;border:1px solid #2a2a4a;border-radius:12px;padding:18px;margin-bottom:16px}
.card h3{font-size:.82rem;font-weight:700;text-transform:uppercase;letter-spacing:.8px;color:#64b5f6;margin-bottom:14px}
label{display:block;font-size:.78rem;color:#9090b0;margin-bottom:5px;margin-top:10px}
select{width:100%;background:#0f0f1a;border:1px solid #2a2a4a;border-radius:7px;padding:8px 10px;color:#e0e0f0;font-size:.85rem;cursor:pointer}
select:focus{outline:none;border-color:#64b5f6}
.btn{width:100%;padding:10px;border:none;border-radius:8px;font-size:.85rem;font-weight:700;cursor:pointer;transition:all .2s;margin-top:8px}
.btn-blue{background:linear-gradient(135deg,#1565c0,#1976d2);color:#fff}
.btn-blue:hover{background:linear-gradient(135deg,#1976d2,#2196f3)}
.btn-green{background:linear-gradient(135deg,#2e7d32,#388e3c);color:#fff}
.btn-green:hover{background:linear-gradient(135deg,#388e3c,#43a047)}
.btn-red{background:linear-gradient(135deg,#b71c1c,#c62828);color:#fff}
.btn-red:hover{background:linear-gradient(135deg,#c62828,#d32f2f)}
.btn-grey{background:#2a2a4a;color:#9090b0}
.btn-grey:hover{background:#3a3a5a;color:#e0e0f0}
.btn:disabled{opacity:.4;cursor:not-allowed}
.metric-row{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:4px}
.metric{background:#0f0f1a;border-radius:8px;padding:10px;text-align:center}
.metric .val{font-size:1.3rem;font-weight:700;color:#81c784}
.metric .lbl{font-size:.7rem;color:#6060a0;margin-top:2px}
.metric.red .val{color:#ef9a9a}
.metric.blue .val{color:#64b5f6}
.metric.yellow .val{color:#ffcc80}
.main-panel{flex:1;min-width:0}
.grid-container{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;max-width:520px;margin:0 auto}
.cell{background:#1a1a2e;border-radius:10px;padding:8px;position:relative;border:2px solid transparent;cursor:default;transition:all .3s}
.cell.ns-green{border-color:#43a047}
.cell.ew-green{border-color:#1976d2}
.cell.shock{border-color:#f44336;box-shadow:0 0 12px rgba(244,67,54,.5);animation:pulse 1s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.7}}
.cell-label{font-size:.62rem;color:#6060a0;text-align:center;margin-bottom:4px}
.phase-badge{font-size:.65rem;font-weight:700;text-align:center;padding:2px 6px;border-radius:4px;margin-bottom:5px}
.phase-badge.ns{background:#1b5e20;color:#a5d6a7}
.phase-badge.ew{background:#0d47a1;color:#90caf9}
.queue-grid{display:grid;grid-template-columns:1fr 1fr;gap:2px}
.q{text-align:center;font-size:.7rem;font-weight:600;padding:2px 3px;border-radius:3px}
.q-n{background:#263238;color:#80cbc4}
.q-s{background:#263238;color:#80cbc4}
.q-e{background:#1a237e;color:#90caf9}
.q-w{background:#1a237e;color:#90caf9}
.q-total{font-size:.65rem;text-align:center;margin-top:3px;color:#9090b0}
.tabs{display:flex;gap:6px;margin-bottom:16px}
.tab{flex:1;padding:8px;border-radius:8px;font-size:.78rem;font-weight:700;cursor:pointer;text-align:center;border:1.5px solid #2a2a4a;color:#6060a0;background:#1a1a2e;transition:all .2s}
.tab.active{border-color:#64b5f6;color:#64b5f6;background:#16213e}
.reward-chart-wrap{background:#0f0f1a;border-radius:10px;padding:12px;margin-top:8px}
.reward-chart-wrap canvas{width:100%;display:block}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:.72rem;color:#9090b0;margin-top:6px}
.legend span{display:flex;align-items:center;gap:5px}
.dot{width:8px;height:8px;border-radius:50%;display:inline-block}
.compare-grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;margin-top:6px}
.compare-cell{background:#0f0f1a;border-radius:10px;padding:12px;text-align:center}
.compare-cell .strat-name{font-size:.78rem;font-weight:700;color:#64b5f6;margin-bottom:8px}
.compare-cell .strat-val{font-size:1.4rem;font-weight:700;color:#81c784}
.compare-cell .strat-sub{font-size:.7rem;color:#6060a0;margin-top:2px}
.compare-cell.loading .strat-val{color:#ffcc80;font-size:.9rem}
.status-bar{background:#16213e;border-radius:8px;padding:8px 12px;font-size:.78rem;color:#9090b0;margin-bottom:12px;min-height:32px}
.shock-banner{background:linear-gradient(135deg,#7f0000,#b71c1c);border-radius:8px;padding:10px 14px;font-size:.82rem;font-weight:700;color:#ffcdd2;margin-bottom:10px;display:none}
.step-badge{font-size:.72rem;color:#6060a0;text-align:right;margin-bottom:6px}
</style>
</head>
<body>

<div class="header">
  <div style="font-size:1.5rem">🚦</div>
  <h1>SmartSignal++ — Decentralized Traffic Control</h1>
  <span class="badge">OpenEnv Demo</span>
</div>

<div class="layout">
  <!-- Sidebar -->
  <div class="sidebar">

    <div class="card">
      <h3>Episode Setup</h3>
      <label>Difficulty</label>
      <select id="task-type">
        <option value="easy">Easy (λ=0.3, 50 steps)</option>
        <option value="medium" selected>Medium (λ=0.5, 100 steps)</option>
        <option value="hard">Hard (λ=0.7, 150 steps + shock)</option>
      </select>
      <label>Strategy</label>
      <select id="strategy">
        <option value="fixed">Fixed Timer (baseline)</option>
        <option value="greedy">Greedy — local-only</option>
        <option value="smart" selected>SmartSignal++ — neighbor-aware</option>
      </select>
      <button class="btn btn-blue" onclick="doReset()">↺ Reset Episode</button>
    </div>

    <div class="card">
      <h3>Metrics</h3>
      <div class="metric-row">
        <div class="metric red"><div class="val" id="m-queue">—</div><div class="lbl">Total Queue</div></div>
        <div class="metric green"><div class="val" id="m-throughput">—</div><div class="lbl">Throughput</div></div>
      </div>
      <div class="metric-row">
        <div class="metric blue"><div class="val" id="m-cumulative">—</div><div class="lbl">Cum. Throughput</div></div>
        <div class="metric yellow"><div class="val" id="m-reward">—</div><div class="lbl">Last Reward</div></div>
      </div>
      <div class="metric-row">
        <div class="metric"><div class="val" id="m-step" style="color:#e0e0f0">0/50</div><div class="lbl">Step</div></div>
        <div class="metric"><div class="val" id="m-cum-reward" style="color:#e0e0f0">—</div><div class="lbl">Cum. Reward</div></div>
      </div>
    </div>

    <div class="card">
      <h3>Controls</h3>
      <button class="btn btn-green" id="btn-step" onclick="doStep()" disabled>▶ Step</button>
      <button class="btn btn-green" id="btn-run" onclick="doRun()" disabled>⏩ Run All</button>
      <button class="btn btn-grey" id="btn-stop" onclick="doStop()" style="display:none">⏹ Stop</button>
      <button class="btn btn-red" style="margin-top:14px" onclick="doCompare()">⚖ Compare All Strategies</button>
    </div>

  </div>

  <!-- Main panel -->
  <div class="main-panel">

    <div class="status-bar" id="status-bar">Press ↺ Reset Episode to start.</div>
    <div class="shock-banner" id="shock-banner">⚡ TRAFFIC SHOCK EVENT — Sudden surge at intersection highlighted in red!</div>
    <div class="step-badge" id="step-badge"></div>

    <div class="tabs">
      <div class="tab active" id="tab-grid" onclick="switchTab('grid')">🗺 Grid View</div>
      <div class="tab" id="tab-chart" onclick="switchTab('chart')">📈 Reward Chart</div>
      <div class="tab" id="tab-compare" onclick="switchTab('compare')">⚖ Comparison</div>
    </div>

    <!-- Grid view -->
    <div id="panel-grid">
      <div class="legend" style="margin-bottom:10px">
        <span><span class="dot" style="background:#43a047"></span>NS-Green (↕)</span>
        <span><span class="dot" style="background:#1976d2"></span>EW-Green (↔)</span>
        <span><span class="dot" style="background:#f44336"></span>Shock</span>
        <span style="color:#9090b0;font-size:.7rem">N/S=NorthSouth queue · E/W=EastWest queue</span>
      </div>
      <div class="grid-container" id="traffic-grid"></div>
    </div>

    <!-- Reward chart -->
    <div id="panel-chart" style="display:none">
      <div class="reward-chart-wrap">
        <canvas id="reward-canvas" height="220"></canvas>
      </div>
      <div class="legend">
        <span><span class="dot" style="background:#81c784"></span>Step reward</span>
        <span><span class="dot" style="background:#64b5f6"></span>Cumulative reward</span>
        <span><span class="dot" style="background:#ffcc80"></span>Throughput</span>
      </div>
    </div>

    <!-- Comparison view -->
    <div id="panel-compare" style="display:none">
      <div style="font-size:.82rem;color:#9090b0;margin-bottom:12px">
        Runs a full episode for each strategy with the same seed and difficulty, then compares final metrics.
      </div>
      <div class="compare-grid" id="compare-grid">
        <div class="compare-cell"><div class="strat-name">Fixed Timer</div><div class="strat-val loading" id="cmp-fixed">—</div><div class="strat-sub" id="cmp-fixed-sub">Not run yet</div></div>
        <div class="compare-cell"><div class="strat-name">Greedy</div><div class="strat-val loading" id="cmp-greedy">—</div><div class="strat-sub" id="cmp-greedy-sub">Not run yet</div></div>
        <div class="compare-cell"><div class="strat-name">SmartSignal++</div><div class="strat-val loading" id="cmp-smart">—</div><div class="strat-sub" id="cmp-smart-sub">Not run yet</div></div>
      </div>
      <div style="margin-top:14px;display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px">
        <div class="compare-cell" style="background:#0f0f1a">
          <div class="strat-name">Fixed Timer</div>
          <div style="font-size:.72rem;color:#9090b0;margin-top:4px">Cum. Throughput</div>
          <div class="strat-val" id="cmp-fixed-tp" style="font-size:1rem">—</div>
        </div>
        <div class="compare-cell" style="background:#0f0f1a">
          <div class="strat-name">Greedy</div>
          <div style="font-size:.72rem;color:#9090b0;margin-top:4px">Cum. Throughput</div>
          <div class="strat-val" id="cmp-greedy-tp" style="font-size:1rem">—</div>
        </div>
        <div class="compare-cell" style="background:#0f0f1a">
          <div class="strat-name">SmartSignal++</div>
          <div style="font-size:.72rem;color:#9090b0;margin-top:4px">Cum. Throughput</div>
          <div class="strat-val" id="cmp-smart-tp" style="font-size:1rem">—</div>
        </div>
      </div>
    </div>

  </div>
</div>

<script>
// ── State ─────────────────────────────────────────────────────────────────────
let currentObs       = null;
let rewardHistory    = [];
let cumRewardHistory = [];
let throughputHistory= [];
let cumReward        = 0;
let running          = false;
let runHandle        = null;
let activeTab        = 'grid';

// ── Tab switching ─────────────────────────────────────────────────────────────
function switchTab(name) {
  activeTab = name;
  ['grid','chart','compare'].forEach(t => {
    document.getElementById('tab-' + t).classList.toggle('active', t === name);
    document.getElementById('panel-' + t).style.display = (t === name) ? '' : 'none';
  });
  if(name === 'chart') drawChart();
}

// ── Reset ─────────────────────────────────────────────────────────────────────
async function doReset() {
  doStop();
  const taskType = document.getElementById('task-type').value;
  setStatus('Resetting episode…');
  try {
    const r   = await fetch('/demo/reset', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({task_type: taskType})});
    const obs = await r.json();
    currentObs = obs;
    rewardHistory     = [];
    cumRewardHistory  = [];
    throughputHistory = [];
    cumReward         = 0;
    updateGrid(obs);
    updateMetrics(obs, null);
    document.getElementById('btn-step').disabled = false;
    document.getElementById('btn-run').disabled  = false;
    document.getElementById('shock-banner').style.display = 'none';
    setStatus(`Episode started · ${taskType.toUpperCase()} · ${obs.max_steps} steps · strategy: ${document.getElementById('strategy').value}`);
  } catch(e) {
    setStatus('Error: ' + e.message);
  }
}

// ── Step ──────────────────────────────────────────────────────────────────────
async function doStep() {
  if(!currentObs) { setStatus('Reset first.'); return; }
  if(currentObs.done) { setStatus('Episode done. Press Reset.'); return; }
  const strategy = document.getElementById('strategy').value;
  try {
    const r    = await fetch('/demo/step', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({strategy})});
    const data = await r.json();
    if(data.error) { setStatus('Error: ' + data.error); return; }
    currentObs = data.observation;
    const reward = data.reward || 0;
    cumReward += reward;
    rewardHistory.push(reward);
    cumRewardHistory.push(cumReward);
    throughputHistory.push(currentObs.throughput_this_step);
    updateGrid(currentObs, data.actions);
    updateMetrics(currentObs, reward, cumReward);
    if(currentObs.shock_active) {
      document.getElementById('shock-banner').style.display = '';
    } else {
      document.getElementById('shock-banner').style.display = 'none';
    }
    if(activeTab === 'chart') drawChart();
    if(currentObs.done) {
      setStatus(`Episode complete! Cumulative reward: ${cumReward.toFixed(3)} · Throughput: ${currentObs.cumulative_throughput}`);
      document.getElementById('btn-step').disabled = true;
      document.getElementById('btn-run').disabled  = true;
    } else {
      setStatus(`Step ${currentObs.step_number}/${currentObs.max_steps} · reward: ${reward.toFixed(3)} · queue: ${currentObs.total_congestion}`);
    }
  } catch(e) {
    setStatus('Error: ' + e.message);
  }
}

// ── Run all ───────────────────────────────────────────────────────────────────
function doRun() {
  if(!currentObs || currentObs.done) return;
  running = true;
  document.getElementById('btn-run').style.display  = 'none';
  document.getElementById('btn-stop').style.display = '';
  runNext();
}

async function runNext() {
  if(!running || !currentObs || currentObs.done) { doStop(); return; }
  await doStep();
  if(running && currentObs && !currentObs.done) {
    runHandle = setTimeout(runNext, 220);
  } else {
    doStop();
  }
}

function doStop() {
  running = false;
  if(runHandle) { clearTimeout(runHandle); runHandle = null; }
  document.getElementById('btn-run').style.display  = '';
  document.getElementById('btn-stop').style.display = 'none';
}

// ── Compare ───────────────────────────────────────────────────────────────────
async function doCompare() {
  switchTab('compare');
  const taskType = document.getElementById('task-type').value;
  ['fixed','greedy','smart'].forEach(s => {
    document.getElementById('cmp-' + s).textContent     = '…';
    document.getElementById('cmp-' + s + '-sub').textContent = 'Running…';
    document.getElementById('cmp-' + s + '-tp').textContent  = '…';
  });
  setStatus('Running comparison (3 full episodes)…');
  const results = {};
  for(const strat of ['fixed','greedy','smart']) {
    try {
      const r = await fetch('/demo/simulate', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({task_type: taskType, strategy: strat, seed: 42})});
      const d = await r.json();
      results[strat] = d;
      document.getElementById('cmp-' + strat).textContent = d.final_cumulative_reward.toFixed(3);
      document.getElementById('cmp-' + strat + '-sub').textContent = `${d.total_steps} steps`;
      document.getElementById('cmp-' + strat + '-tp').textContent  = d.final_throughput;
    } catch(e) {
      document.getElementById('cmp-' + strat).textContent = 'Error';
    }
  }
  const best = Object.entries(results).sort((a,b)=>b[1].final_cumulative_reward - a[1].final_cumulative_reward)[0];
  setStatus(`Comparison done. Best strategy: ${best[0]} (reward ${best[1].final_cumulative_reward.toFixed(3)})`);
}

// ── Grid render ───────────────────────────────────────────────────────────────
function qColor(q) {
  if(q === 0)  return '#1b2a1b';
  if(q <= 5)   return '#2e7d32';
  if(q <= 15)  return '#f57f17';
  return '#b71c1c';
}

function updateGrid(obs, actions) {
  const container = document.getElementById('traffic-grid');
  container.innerHTML = '';
  obs.grid.forEach((cell, idx) => {
    const isShock = obs.shock_active && obs.shock_row === cell.row && obs.shock_col === cell.col;
    const phase   = cell.current_phase;
    const sw      = actions ? (actions[idx] === 1) : false;

    const div = document.createElement('div');
    div.className = 'cell ' + (isShock ? 'shock' : (phase === 0 ? 'ns-green' : 'ew-green'));

    div.innerHTML = `
      <div class="cell-label">(${cell.row},${cell.col})</div>
      <div class="phase-badge ${phase===0?'ns':'ew'}">${phase===0?'↕ NS':'↔ EW'}${sw?' ⇄':''}</div>
      <div class="queue-grid">
        <div class="q q-n" style="background:${qColor(cell.queue_north)}">N:${cell.queue_north}</div>
        <div class="q q-s" style="background:${qColor(cell.queue_south)}">S:${cell.queue_south}</div>
        <div class="q q-e" style="background:${qColor(cell.queue_east)}">E:${cell.queue_east}</div>
        <div class="q q-w" style="background:${qColor(cell.queue_west)}">W:${cell.queue_west}</div>
      </div>
      <div class="q-total">Σ${cell.total_queue} | P:${cell.neighbor_pressure.toFixed(1)}</div>
    `;
    container.appendChild(div);
  });
}

// ── Metrics ───────────────────────────────────────────────────────────────────
function updateMetrics(obs, reward, cumR) {
  document.getElementById('m-queue').textContent      = obs.total_congestion;
  document.getElementById('m-throughput').textContent = obs.throughput_this_step;
  document.getElementById('m-cumulative').textContent = obs.cumulative_throughput;
  document.getElementById('m-reward').textContent     = reward !== null ? reward.toFixed(3) : '—';
  document.getElementById('m-step').textContent       = `${obs.step_number}/${obs.max_steps}`;
  document.getElementById('m-cum-reward').textContent = cumR !== undefined ? cumR.toFixed(2) : '—';
  document.getElementById('step-badge').textContent   = obs.step_number > 0 ? `Step ${obs.step_number} of ${obs.max_steps} (${Math.round(100*obs.step_number/obs.max_steps)}%)` : '';
}

// ── Chart ─────────────────────────────────────────────────────────────────────
function drawChart() {
  const canvas = document.getElementById('reward-canvas');
  const w = canvas.parentElement.offsetWidth - 24;
  canvas.width  = w;
  canvas.height = 220;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, w, 220);

  const n = rewardHistory.length;
  if(n === 0) {
    ctx.fillStyle = '#4060a0';
    ctx.font = '13px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('No data yet. Run some steps first.', w/2, 110);
    return;
  }

  const padL=40, padR=10, padT=10, padB=25;
  const pw = w - padL - padR;
  const ph = 220 - padT - padB;

  function xPos(i) { return padL + (i / (n-1 || 1)) * pw; }

  function drawSeries(data, color, yMin, yMax) {
    const yRange = yMax - yMin || 1;
    ctx.strokeStyle = color;
    ctx.lineWidth   = 2;
    ctx.beginPath();
    data.forEach((v, i) => {
      const x = xPos(i);
      const y = padT + ph - ((v - yMin) / yRange) * ph;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  const allReward = rewardHistory.concat(cumRewardHistory);
  const rMin = Math.min(...allReward) * 1.1;
  const rMax = Math.max(...allReward) * 1.1 || 0.1;
  const tpMax = Math.max(...throughputHistory) * 1.1 || 1;

  // Grid lines
  ctx.strokeStyle = '#2a2a4a';
  ctx.lineWidth   = 1;
  for(let i=0; i<=4; i++) {
    const y = padT + (i/4)*ph;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w-padR, y); ctx.stroke();
  }

  // Throughput bars (background)
  ctx.fillStyle = 'rgba(255,204,128,0.15)';
  throughputHistory.forEach((v, i) => {
    const x = xPos(i) - (pw/(n-1||1))/2;
    const barW = Math.max(2, pw/(n-1||1) - 2);
    const barH = (v / tpMax) * ph;
    ctx.fillRect(x, padT + ph - barH, barW, barH);
  });

  drawSeries(cumRewardHistory, '#64b5f6', rMin, rMax);
  drawSeries(rewardHistory,    '#81c784', rMin, rMax);

  // Axis labels
  ctx.fillStyle   = '#6060a0';
  ctx.font        = '11px sans-serif';
  ctx.textAlign   = 'right';
  ctx.fillText(rMax.toFixed(1), padL-4, padT+6);
  ctx.fillText(rMin.toFixed(1), padL-4, padT+ph);
  ctx.textAlign = 'center';
  ctx.fillText('Step', padL + pw/2, 220-4);
}

// ── Helpers ───────────────────────────────────────────────────────────────────
function setStatus(msg) {
  document.getElementById('status-bar').textContent = msg;
}
</script>
</body>
</html>
"""


@app.get("/demo", response_class=HTMLResponse)
async def demo_ui(request: Request):
    return HTMLResponse(content=_DEMO_HTML)


# ── Entry point ───────────────────────────────────────────────────────────────

def main(host: str = "0.0.0.0", port: int = 8000) -> None:
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
