#!/usr/bin/env python3
# benchmark_server.py
"""
Goal Recognition Benchmark Server
===================================
REST API + live web dashboard for running and visualising paper experiments.

Usage:
    pip install flask
    python benchmark_server.py
    # Open http://localhost:5000

API endpoints:
    GET  /api/domains        — list available domains
    POST /api/run            — start experiment (returns job_id)
    GET  /api/job/<id>       — poll job status + results
    GET  /api/results        — all completed results
    DELETE /api/results      — clear results
    GET  /health             — health check
"""

from __future__ import annotations
import json, sys, time, threading, uuid
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from flask import Flask, request, jsonify, Response
    FLASK_OK = True
except ImportError:
    FLASK_OK = False
    print("Flask not installed. Run: pip install flask")
    sys.exit(1)

from gr_benchmark.environments       import ObservationGenerator, make_open_grid, make_maze_grid
from gr_benchmark.environments       import make_3block_world, make_standard_goals_3block
from gr_benchmark.environments.hanoi      import make_hanoi, make_hanoi_goals
from gr_benchmark.environments.four_rooms import make_four_rooms, make_four_rooms_goals
from gr_benchmark.recognisers.landmark    import LandmarkRecogniser

OBS_LEVELS = [0.10, 0.30, 0.50, 0.70, 1.00]
MODES      = ["hgc", "huniq", "filter"]

app  = Flask(__name__)
JOBS: dict[str, dict] = {}   # job_id → {status, progress, results, error}
RESULTS_STORE: list   = []   # all completed experiment rows


# ─── Domain factory ─────────────────────────────────────────────────

DOMAIN_META = {
    "GridOpen":    {"desc": "5×5 open grid, 4 corner goals"},
    "GridMaze":    {"desc": "5×5 maze grid, reachable goals"},
    "BlocksWorld": {"desc": "3-block world, 6 stacking goals"},
    "Hanoi":       {"desc": "3-disk 3-peg Towers of Hanoi"},
    "FourRooms":   {"desc": "11×11 four-room grid"},
}


def make_domain(name: str):
    if name == "GridOpen":
        env = make_open_grid(5)
        return env, (0,0), (4,4), [(4,4),(0,4),(4,0),(2,2)]
    if name == "GridMaze":
        env = make_maze_grid()
        start = (0,0)
        goals = [g for g in [(4,4),(0,4),(4,0),(2,2)] if env.optimal_plan(start,g)]
        return env, start, goals[0], goals
    if name == "BlocksWorld":
        env = make_3block_world()
        s, g, gs = make_standard_goals_3block()
        return env, s, g, gs
    if name == "Hanoi":
        env = make_hanoi(n_disks=3, n_pegs=3)
        s, g, gs = make_hanoi_goals(env)
        return env, s, g, gs
    if name == "FourRooms":
        env = make_four_rooms(11)
        s, g, gs = make_four_rooms_goals(env)
        return env, s, g, gs
    raise ValueError(f"Unknown domain: {name}")


# ─── Background experiment worker ───────────────────────────────────

def run_experiment_job(job_id: str, domain: str, modes: list[str],
                       n_episodes: int, obs_levels: list[float], seed: int):
    job = JOBS[job_id]
    job["status"]   = "running"
    job["started"]  = time.time()
    job["results"]  = []
    job["progress"] = 0

    try:
        env, start, true_goal, goals = make_domain(domain)
        gen = ObservationGenerator(env, seed=seed)
        total_steps = len(modes) * len(obs_levels) * n_episodes

        for mode in modes:
            rec = LandmarkRecogniser(env, mode=mode, threshold=0.0)
            for obs in obs_levels:
                correct = total = 0
                for ep in range(n_episodes):
                    try:
                        prob   = gen.generate(start, true_goal, goals,
                                              observability=obs, noise_rate=0.0,
                                              episode_id=ep)
                        result = rec.recognise(prob)
                        correct += int(result.correct)
                        total   += 1
                    except Exception:
                        total += 1
                    job["progress"] += 1

                row = {
                    "domain":      domain,
                    "mode":        mode,
                    "obs_pct":     obs,
                    "obs_label":   f"{int(obs*100)}%",
                    "correct":     correct,
                    "total":       total,
                    "accuracy":    round(correct/total, 3) if total else 0,
                    "timestamp":   time.time(),
                }
                job["results"].append(row)
                RESULTS_STORE.append(row)

        job["status"]  = "done"
        job["elapsed"] = round(time.time() - job["started"], 2)

    except Exception as e:
        job["status"] = "error"
        job["error"]  = str(e)


# ─── API endpoints ───────────────────────────────────────────────────

@app.route("/health")
def health():
    return jsonify({"status": "ok", "time": time.time()})


@app.route("/api/domains")
def api_domains():
    return jsonify([
        {"name": name, **meta}
        for name, meta in DOMAIN_META.items()
    ])


@app.route("/api/run", methods=["POST"])
def api_run():
    body = request.json or {}
    domain     = body.get("domain", "BlocksWorld")
    modes      = body.get("modes",  MODES)
    n_episodes = int(body.get("episodes", 20))
    obs_levels = [float(o) for o in body.get("obs_levels", OBS_LEVELS)]
    seed       = int(body.get("seed", 42))

    if domain not in DOMAIN_META:
        return jsonify({"error": f"Unknown domain: {domain}"}), 400

    job_id = str(uuid.uuid4())[:8]
    JOBS[job_id] = {
        "id":       job_id,
        "domain":   domain,
        "modes":    modes,
        "episodes": n_episodes,
        "status":   "queued",
        "progress": 0,
        "results":  [],
    }

    t = threading.Thread(
        target=run_experiment_job,
        args=(job_id, domain, modes, n_episodes, obs_levels, seed),
        daemon=True,
    )
    t.start()
    return jsonify({"job_id": job_id, "status": "queued"})


@app.route("/api/job/<job_id>")
def api_job(job_id):
    if job_id not in JOBS:
        return jsonify({"error": "Job not found"}), 404
    job  = JOBS[job_id]
    data = dict(job)
    # Add progress percentage
    modes      = data.get("modes",    MODES)
    n_episodes = data.get("episodes", 20)
    total_steps = len(modes) * len(OBS_LEVELS) * n_episodes
    data["progress_pct"] = round(data["progress"] / max(total_steps, 1) * 100)
    return jsonify(data)


@app.route("/api/results")
def api_results():
    domain = request.args.get("domain")
    mode   = request.args.get("mode")
    rows   = RESULTS_STORE
    if domain: rows = [r for r in rows if r["domain"] == domain]
    if mode:   rows = [r for r in rows if r["mode"]   == mode]

    # Aggregate by domain+mode+obs
    agg = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in rows:
        key = (r["domain"], r["mode"], r["obs_pct"])
        agg[key]["correct"] += r["correct"]
        agg[key]["total"]   += r["total"]

    out = []
    for (dom, md, obs), v in sorted(agg.items()):
        out.append({
            "domain":   dom,
            "mode":     md,
            "obs_pct":  obs,
            "obs_label": f"{int(obs*100)}%",
            "accuracy": round(v["correct"]/v["total"], 3) if v["total"] else 0,
            "correct":  v["correct"],
            "total":    v["total"],
        })
    return jsonify(out)


@app.route("/api/results", methods=["DELETE"])
def api_clear():
    RESULTS_STORE.clear()
    JOBS.clear()
    return jsonify({"status": "cleared"})


@app.route("/api/jobs")
def api_jobs():
    return jsonify([
        {"id": j["id"], "domain": j["domain"],
         "status": j["status"], "progress_pct":
         round(j["progress"] / max(len(j.get("modes",MODES))*len(OBS_LEVELS)*j.get("episodes",20),1)*100)}
        for j in JOBS.values()
    ])


# ─── Dashboard HTML ──────────────────────────────────────────────────

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Goal Recognition Benchmark</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; min-height: 100vh; }
header { background: #1e293b; padding: 1rem 2rem; border-bottom: 1px solid #334155;
         display: flex; align-items: center; gap: 1rem; }
header h1 { font-size: 1.25rem; font-weight: 700; color: #f1f5f9; }
header span { color: #64748b; font-size: 0.85rem; }
.container { max-width: 1200px; margin: 0 auto; padding: 1.5rem; }
.grid { display: grid; grid-template-columns: 300px 1fr; gap: 1.5rem; }
.card { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 1.25rem; }
.card h2 { font-size: 0.9rem; text-transform: uppercase; letter-spacing: .05em;
           color: #94a3b8; margin-bottom: 1rem; }
.form-group { margin-bottom: 0.75rem; }
label { display: block; font-size: 0.8rem; color: #94a3b8; margin-bottom: 0.25rem; }
select, input { width: 100%; background: #0f172a; border: 1px solid #334155;
                color: #e2e8f0; padding: 0.45rem 0.6rem; border-radius: 4px; font-size: 0.9rem; }
.checkboxes { display: flex; gap: 0.5rem; flex-wrap: wrap; }
.checkboxes label { display: flex; align-items: center; gap: 0.3rem; font-size: 0.85rem;
                    color: #e2e8f0; cursor: pointer; }
.checkboxes input { width: auto; }
button { width: 100%; padding: 0.6rem; background: #3b82f6; color: white; border: none;
         border-radius: 4px; cursor: pointer; font-weight: 600; margin-top: 0.5rem; }
button:hover { background: #2563eb; }
button.danger { background: #ef4444; }
button.danger:hover { background: #dc2626; }
.status { font-size: 0.8rem; color: #94a3b8; margin-top: 0.5rem; min-height: 1.2rem; }
.status.running { color: #fbbf24; }
.status.done    { color: #34d399; }
.status.error   { color: #f87171; }
table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
th { text-align: left; padding: 0.5rem 0.6rem; color: #94a3b8; font-weight: 600;
     border-bottom: 1px solid #334155; font-size: 0.75rem; text-transform: uppercase; }
td { padding: 0.45rem 0.6rem; border-bottom: 1px solid #1e293b; }
tr:hover td { background: #0f172a; }
.badge { display: inline-block; padding: 0.1rem 0.4rem; border-radius: 999px; font-size: 0.75rem; font-weight: 700; }
.badge-hgc    { background: #1e3a5f; color: #60a5fa; }
.badge-huniq  { background: #1e3a5f; color: #a78bfa; }
.badge-filter { background: #1e3a5f; color: #34d399; }
.acc-high { color: #34d399; font-weight: 700; }
.acc-mid  { color: #fbbf24; }
.acc-low  { color: #f87171; }
.job-row { display: flex; justify-content: space-between; align-items: center;
           padding: 0.4rem 0; border-bottom: 1px solid #334155; font-size: 0.8rem; }
.prog { height: 4px; background: #334155; border-radius: 2px; margin-top: 0.3rem; }
.prog-bar { height: 100%; background: #3b82f6; border-radius: 2px; transition: width .3s; }
.empty { color: #475569; text-align: center; padding: 2rem; }
</style>
</head>
<body>
<header>
  <h1>⚡ Goal Recognition Benchmark</h1>
  <span>Pereira, Oren & Meneguzzi (2020) — Live Experiment Runner</span>
</header>
<div class="container">
<div class="grid">
  <!-- Control Panel -->
  <div>
    <div class="card" style="margin-bottom:1rem">
      <h2>Run Experiment</h2>
      <div class="form-group">
        <label>Domain</label>
        <select id="domain">
          <option>BlocksWorld</option>
          <option>Hanoi</option>
          <option>FourRooms</option>
          <option>GridMaze</option>
          <option>GridOpen</option>
        </select>
      </div>
      <div class="form-group">
        <label>Modes</label>
        <div class="checkboxes">
          <label><input type="checkbox" id="mode-hgc" checked> hgc</label>
          <label><input type="checkbox" id="mode-huniq" checked> huniq</label>
          <label><input type="checkbox" id="mode-filter" checked> filter</label>
        </div>
      </div>
      <div class="form-group">
        <label>Episodes per setting</label>
        <input type="number" id="episodes" value="20" min="5" max="200">
      </div>
      <div class="form-group">
        <label>Random seed</label>
        <input type="number" id="seed" value="42">
      </div>
      <button onclick="runExperiment()">▶ Run</button>
      <div class="status" id="run-status"></div>
    </div>

    <div class="card">
      <h2>Active Jobs</h2>
      <div id="jobs-list"><div class="empty">No jobs yet</div></div>
      <button class="danger" onclick="clearAll()" style="margin-top:1rem">✕ Clear All</button>
    </div>
  </div>

  <!-- Results -->
  <div class="card">
    <h2>Results — Accuracy by Observability</h2>
    <div id="results-container">
      <div class="empty">Run an experiment to see results here</div>
    </div>
  </div>
</div>
</div>

<script>
const OBS = [0.1, 0.3, 0.5, 0.7, 1.0];
let activeJobs = [];
let pollTimer  = null;

function accClass(v) {
  if (v >= 0.8) return 'acc-high';
  if (v >= 0.5) return 'acc-mid';
  return 'acc-low';
}

async function runExperiment() {
  const domain   = document.getElementById('domain').value;
  const episodes = parseInt(document.getElementById('episodes').value);
  const seed     = parseInt(document.getElementById('seed').value);
  const modes    = ['hgc','huniq','filter'].filter(m =>
    document.getElementById(`mode-${m}`).checked);
  if (!modes.length) { alert('Select at least one mode'); return; }

  const st = document.getElementById('run-status');
  st.className = 'status running';
  st.textContent = 'Submitting...';

  const resp = await fetch('/api/run', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({domain, modes, episodes, seed})
  });
  const data = await resp.json();
  if (data.job_id) {
    activeJobs.push(data.job_id);
    st.textContent = `Job ${data.job_id} queued`;
    if (!pollTimer) pollTimer = setInterval(poll, 1000);
  } else {
    st.className = 'status error';
    st.textContent = data.error || 'Error';
  }
}

async function poll() {
  await Promise.all(activeJobs.map(async id => {
    const resp = await fetch(`/api/job/${id}`);
    const job  = await resp.json();
    if (job.status === 'done' || job.status === 'error') {
      activeJobs = activeJobs.filter(j => j !== id);
    }
  }));
  await refreshJobs();
  await refreshResults();
  if (!activeJobs.length) { clearInterval(pollTimer); pollTimer = null; }
}

async function refreshJobs() {
  const resp = await fetch('/api/jobs');
  const jobs = await resp.json();
  const el   = document.getElementById('jobs-list');
  if (!jobs.length) { el.innerHTML = '<div class="empty">No jobs</div>'; return; }
  el.innerHTML = jobs.map(j => `
    <div class="job-row">
      <span>${j.id} — ${j.domain}</span>
      <span class="${j.status==='done'?'acc-high':j.status==='error'?'acc-low':'acc-mid'}">${j.status}</span>
    </div>
    <div class="prog"><div class="prog-bar" style="width:${j.progress_pct}%"></div></div>
  `).join('');
}

async function refreshResults() {
  const resp = await fetch('/api/results');
  const rows = await resp.json();
  const el   = document.getElementById('results-container');
  if (!rows.length) { el.innerHTML = '<div class="empty">No results yet</div>'; return; }

  // Group by domain
  const byDomain = {};
  for (const r of rows) {
    if (!byDomain[r.domain]) byDomain[r.domain] = {};
    if (!byDomain[r.domain][r.mode]) byDomain[r.domain][r.mode] = {};
    byDomain[r.domain][r.mode][r.obs_pct] = r.accuracy;
  }

  let html = '';
  for (const [domain, modes] of Object.entries(byDomain)) {
    html += `<div style="margin-bottom:1.5rem">
      <div style="font-weight:700;margin-bottom:.5rem;color:#f1f5f9">${domain}</div>
      <table><thead><tr>
        <th>Mode</th>
        ${OBS.map(o=>`<th>${Math.round(o*100)}%</th>`).join('')}
        <th>Avg</th>
      </tr></thead><tbody>`;
    for (const [mode, obsMap] of Object.entries(modes)) {
      const vals = OBS.map(o => obsMap[o] ?? null);
      const avg  = vals.filter(v=>v!==null).reduce((a,b)=>a+b,0) / Math.max(vals.filter(v=>v!==null).length,1);
      html += `<tr>
        <td><span class="badge badge-${mode}">${mode}</span></td>
        ${vals.map(v => v===null ? '<td>—</td>' :
          `<td class="${accClass(v)}">${(v*100).toFixed(0)}%</td>`).join('')}
        <td class="${accClass(avg)}" style="font-weight:700">${(avg*100).toFixed(0)}%</td>
      </tr>`;
    }
    html += `</tbody></table></div>`;
  }
  el.innerHTML = html;
}

async function clearAll() {
  await fetch('/api/results', {method:'DELETE'});
  activeJobs = [];
  document.getElementById('jobs-list').innerHTML = '<div class="empty">No jobs</div>';
  document.getElementById('results-container').innerHTML = '<div class="empty">Cleared</div>';
  document.getElementById('run-status').textContent = '';
}

// Initial load
refreshJobs();
refreshResults();
</script>
</body>
</html>"""


@app.route("/")
def dashboard():
    return Response(DASHBOARD_HTML, mimetype="text/html")


if __name__ == "__main__":
    port = 5000
    print(f"\n  Goal Recognition Benchmark Server")
    print(f"  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"  Dashboard: http://localhost:{port}")
    print(f"  API docs:  http://localhost:{port}/api/domains")
    print(f"\n  Press Ctrl+C to stop\n")
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)