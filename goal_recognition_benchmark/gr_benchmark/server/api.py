# gr_benchmark/server/api.py
"""
Goal Recognition Benchmark — REST API Server
=============================================

Start:  gr-benchmark serve --port 8000
Docs:   http://localhost:8000/docs

Endpoints
---------
POST /run              Submit experiment → returns job_id immediately
GET  /status/{job_id}  Poll job status
GET  /results/{job_id} Get results when done
GET  /jobs             List all jobs
DELETE /jobs/{job_id}  Delete a job
GET  /domains          List available domains
GET  /recognisers      List available recognisers
GET  /health           Health check

Example usage:
    import requests

    # Submit job
    r = requests.post("http://localhost:8000/run", json={
        "env": "FourRooms",
        "recogniser": "GRAQL-KL",
        "episodes": 200,
        "n_problems": 10,
        "obs": "0.1,0.3,0.5,0.7,1.0"
    })
    job_id = r.json()["job_id"]

    # Poll until done
    while True:
        s = requests.get(f"http://localhost:8000/status/{job_id}").json()
        if s["status"] in ("done", "error"):
            break
        time.sleep(1)

    # Get results
    results = requests.get(f"http://localhost:8000/results/{job_id}").json()
"""
from __future__ import annotations

import os
import sys
import uuid
import time
import threading
import traceback
from typing import Optional, List

try:
    from fastapi import FastAPI, HTTPException, BackgroundTasks
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field
except ImportError:
    raise ImportError(
        "FastAPI not installed.\n"
        "Run: pip install fastapi uvicorn\n"
        "Or:  pip install -e \".[web]\""
    )

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title        = "Goal Recognition Benchmark API",
    description  = "REST interface for running GR experiments (Pereira 2020, Amado 2022).",
    version      = "1.0.0",
    docs_url     = "/docs",
    redoc_url    = "/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# ── In-memory job store ────────────────────────────────────────────────────────

_jobs:    dict = {}   # job_id → job metadata
_results: dict = {}   # job_id → result data
_lock = threading.Lock()


# ── Pydantic models ───────────────────────────────────────────────────────────

class RunRequest(BaseModel):
    env:          str            = Field("FourRooms",
                                   description="GridOpen|GridMaze|FourRooms|BlocksWorld|Hanoi|Blocks|SkGrid")
    recogniser:   str            = Field("Landmark-hgc",
                                   description="Landmark-hgc|Landmark-huniq|GRAQL-KL|GRAQL-maxutil|GRAQL-DivPoint|Random")
    extractor:    str            = Field("BFS",
                                   description="BFS|RPG|JAR")
    mode:         str            = Field("hgc",
                                   description="hgc|huniq|filter|maxutil|kl|dp")
    episodes:     int            = Field(200,   ge=1,   le=50000)
    n_problems:   int            = Field(10,    ge=1,   le=250)
    obs:          str            = Field("0.1,0.3,0.5,0.7,1.0")
    noise:        str            = Field("0.0")
    threshold:    float          = Field(0.0)
    seed:         int            = Field(42)
    jar_path:     str            = Field("goalrecognizer1.2.jar")
    pddl_dataset: Optional[str]  = Field(None)
    output:       Optional[str]  = Field(None)


class JobStatus(BaseModel):
    job_id:   str
    status:   str            # queued | running | done | error
    env:      str
    recogniser: str
    created:  float
    finished: Optional[float] = None
    error:    Optional[str]   = None
    progress: Optional[str]   = None


class ObsByMethod(BaseModel):
    accuracy: float
    spread:   float
    n:        int


class JobResult(BaseModel):
    job_id:     str
    env:        str
    recogniser: str
    summary:    dict   # {obs_level: {accuracy, spread, n}}
    overall:    dict   # {accuracy, spread, n, runtime_ms}
    elapsed_s:  float


# ── Background experiment runner ──────────────────────────────────────────────

def _run_experiment(job_id: str, req: RunRequest):
    """Run in background thread. Updates _jobs and _results."""
    with _lock:
        _jobs[job_id]["status"]   = "running"
        _jobs[job_id]["progress"] = "Building environment..."

    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        from gr_benchmark.cli import (
            _build_env, _build_recogniser, _default_goals,
            _normalise_train, PDDL_DOMAINS)
        from gr_benchmark.recognisers.landmark_jar import run_jar_domain
        from gr_benchmark.experiments.runner import ExperimentRunner
        from gr_benchmark.metrics import compute_summary_table

        obs_levels  = [float(x) for x in req.obs.split(",")]
        noise_rates = [float(x) for x in req.noise.split(",")]

        # ── Pereira PDDL domain — two sub-paths ───────────────────────────────
        if req.env in PDDL_DOMAINS:
            if not req.pddl_dataset:
                raise ValueError(f"{req.env} is a Pereira PDDL domain — pddl_dataset required")

            domain_dir = os.path.join(req.pddl_dataset, req.env)

            # Path A: JAR recogniser
            if "JAR" in req.recogniser:
                jar_mode = ("huniq"  if "huniq"  in req.recogniser else
                            "filter" if "filter" in req.recogniser else "hgc")
                with _lock:
                    _jobs[job_id]["progress"] = f"Running JAR on {req.env}..."
                t0 = time.time()
                jar_results = run_jar_domain(
                    domain_name = req.env,
                    domain_dir  = domain_dir,
                    jar_path    = req.jar_path,
                    modes       = [jar_mode],
                    max_per_obs = req.n_problems,
                    threshold   = req.threshold,
                )
                elapsed = time.time() - t0
                data = jar_results.get(jar_mode, {})
                summary = {}
                total_c = total_n = 0
                for obs_pct, d in sorted(data.items()):
                    n = d.get("total", 0); c = d.get("correct", 0)
                    acc = c / n if n else 0.0
                    spd = d.get("spread", 0) / n if n else 0.0
                    summary[str(int(obs_pct * 100))] = {
                        "accuracy": round(acc, 3), "spread": round(spd, 2), "n": n}
                    total_c += c; total_n += n
                total_spread = sum(v.get("spread",0) for v in summary.values())
                n_obs_levels = max(len(summary), 1)
                result = {
                    "job_id": job_id, "env": req.env, "recogniser": req.recogniser,
                    "summary": summary,
                    "overall": {"accuracy": round(total_c/max(total_n,1),3),
                                "spread": round(total_spread/n_obs_levels, 2),
                                "n": total_n,
                                "runtime_ms": round(elapsed*1000/max(total_n,1),2)},
                    "elapsed_s": round(elapsed, 2),
                }

            # Path B: Python Landmark on PDDL
            elif req.recogniser.startswith("Landmark"):
                from gr_benchmark.environments.pddl_environment import load_pddl_problem
                from gr_benchmark.recognisers.landmark import LandmarkRecogniser
                from gr_benchmark.gr_interface import ObsAdapter
                from collections import defaultdict
                from pathlib import Path as _Path
                mode = ("huniq" if "huniq" in req.recogniser else
                        "filter" if "filter" in req.recogniser else "hgc")
                OBS_DIRS = {"10":0.10,"30":0.30,"50":0.50,"70":0.70,"100":1.00}
                by_obs = {}
                for d, pct in OBS_DIRS.items():
                    subdir = _Path(domain_dir) / d
                    if subdir.exists():
                        tars = sorted(subdir.glob("*.tar.bz2"))[:req.n_problems]
                        if tars: by_obs[pct] = tars
                data = defaultdict(lambda: {"correct":0,"total":0,"spread":0.0,"rt":0.0})
                with _lock:
                    _jobs[job_id]["progress"] = f"Python Landmark on {req.env}..."
                t0 = time.time()
                for obs_pct, tars in sorted(by_obs.items()):
                    for tar in tars:
                        try:
                            env_p, init, true_goal, goal_set, obs_actions, _ =                                 load_pddl_problem(str(tar))
                            rec = LandmarkRecogniser(env_p, mode=mode, threshold=req.threshold)
                            problem = ObsAdapter(env_p).from_pddl_data(
                                init, true_goal, goal_set, obs_actions, obs_pct)
                            r = rec.recognise(problem)
                            data[obs_pct]["correct"] += int(r.correct)
                            data[obs_pct]["rt"]      += r.runtime_ms
                            data[obs_pct]["total"]   += 1
                        except Exception:
                            data[obs_pct]["total"] += 1
                elapsed = time.time() - t0
                summary = {str(int(k*100)): {
                    "accuracy": round(v["correct"]/v["total"],3) if v["total"] else 0,
                    "spread": 0.0, "n": v["total"]}
                    for k, v in sorted(data.items())}
                total_c = sum(v["correct"] for v in data.values())
                total_n = sum(v["total"]   for v in data.values())
                total_spread = sum(v.get("spread",0) for v in summary.values())
                n_obs_levels = max(len(summary), 1)
                result = {
                    "job_id": job_id, "env": req.env, "recogniser": req.recogniser,
                    "summary": summary,
                    "overall": {"accuracy": round(total_c/max(total_n,1),3),
                                "spread": round(total_spread/n_obs_levels, 2),
                                "n": total_n,
                                "runtime_ms": round(elapsed*1000/max(total_n,1),2)},
                    "elapsed_s": round(elapsed, 2),
                }
            else:
                raise ValueError(f"{req.recogniser} not supported on PDDL domains. "
                                 f"Use Landmark-hgc/huniq/filter or Landmark-hgc-JAR")

        else:
            # ── Standard Python environment (tabular + PDDLGym) ───────────────
            with _lock:
                _jobs[job_id]["progress"] = "Building environment..."
            env = _build_env(req.env)

            with _lock:
                _jobs[job_id]["progress"] = "Building recogniser..."
            rec = _build_recogniser(
                req.recogniser, env,
                episodes  = req.episodes,
                extractor = req.extractor,
                jar_path  = req.jar_path,
                threshold = req.threshold,
            )

            # JAR on PDDLGym (--env Blocks --recogniser Landmark-hgc-JAR)
            if getattr(rec, '_is_jar', False):
                if not req.pddl_dataset:
                    raise ValueError("pddl_dataset required for JAR recognisers")
                from gr_benchmark.cli import _env_to_pddl_domain
                domain_dir = os.path.join(req.pddl_dataset, _env_to_pddl_domain(req.env))
                with _lock:
                    _jobs[job_id]["progress"] = "Running JAR..."
                t0 = time.time()
                jar_results = run_jar_domain(
                    domain_name=req.env, domain_dir=domain_dir,
                    jar_path=req.jar_path, modes=[rec._jar_mode],
                    max_per_obs=req.n_problems, threshold=req.threshold,
                )
                elapsed = time.time() - t0
                data = jar_results.get(rec._jar_mode, {})
                summary = {}; total_c = total_n = 0
                for obs_pct, d in sorted(data.items()):
                    n = d.get("total",0); c = d.get("correct",0)
                    summary[str(int(obs_pct*100))] = {
                        "accuracy": round(c/n,3) if n else 0,
                        "spread": round(d.get("spread",0)/n,2) if n else 0, "n": n}
                    total_c += c; total_n += n
                total_spread = sum(v.get("spread",0) for v in summary.values())
                n_obs_levels = max(len(summary), 1)
                result = {
                    "job_id": job_id, "env": req.env, "recogniser": req.recogniser,
                    "summary": summary,
                    "overall": {"accuracy": round(total_c/max(total_n,1),3),
                                "spread": round(total_spread/n_obs_levels, 2),
                                "n": total_n,
                                "runtime_ms": round(elapsed*1000/max(total_n,1),2)},
                    "elapsed_s": round(elapsed, 2),
                }
            else:
                # Standard ExperimentRunner
                # Rotate true_goal across problems so GRAQL must recognise,
                # not memorise. Cycling goal_set ensures each goal is tested
                # an equal number of times across n_problems episodes.
                _, _, goal_set = _default_goals(req.env, env)
                import random as _rnd
                _rng = _rnd.Random(req.seed)
                all_states = env.get_all_states()

                with _lock:
                    _jobs[job_id]["progress"] = "Training..."
                runner = ExperimentRunner(env, [rec],
                                          n_episodes=1, seed=req.seed)
                with _lock:
                    _jobs[job_id]["progress"] = "Running experiments..."
                t0 = time.time()
                results_list = []
                for prob_i in range(req.n_problems):
                    # Vary true goal across problems — genuine recognition
                    true_goal = goal_set[prob_i % len(goal_set)]
                    start     = _rng.choice(all_states)
                    results_list += runner.run(
                        start, true_goal, goal_set,
                        obs_levels=obs_levels, noise_rates=noise_rates)
                elapsed = time.time() - t0
                summary_raw = compute_summary_table(results_list)
                summary = {str(int(float(k)*100)): {
                    "accuracy": round(v,3), "spread": 0.0, "n": req.n_problems}
                    for k, v in summary_raw.get("by_observability",{}).items()}
                result = {
                    "job_id": job_id, "env": req.env, "recogniser": req.recogniser,
                    "summary": summary,
                    "overall": {"accuracy": round(summary_raw.get("accuracy",0),3),
                                "spread": round(summary_raw.get("spread",0),2),
                                "n": summary_raw.get("n_episodes",0),
                                "runtime_ms": round(summary_raw.get("avg_runtime_ms",0),2)},
                    "elapsed_s": round(elapsed, 2),
                }

        with _lock:
            _results[job_id]           = result
            _jobs[job_id]["status"]    = "done"
            _jobs[job_id]["finished"]  = time.time()
            _jobs[job_id]["progress"]  = "Complete"

    except Exception as ex:
        with _lock:
            _jobs[job_id]["status"]   = "error"
            _jobs[job_id]["error"]    = str(ex)
            _jobs[job_id]["finished"] = time.time()
            _jobs[job_id]["progress"] = f"Error: {ex}"


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/run", status_code=202)
async def submit_run(req: RunRequest, background_tasks: BackgroundTasks):
    """Submit a GR experiment. Returns job_id — poll /status/{job_id}."""
    job_id = str(uuid.uuid4())[:8]
    with _lock:
        _jobs[job_id] = {
            "job_id":     job_id,
            "status":     "queued",
            "env":        req.env,
            "recogniser": req.recogniser,
            "created":    time.time(),
            "finished":   None,
            "error":      None,
            "progress":   "Queued",
        }
    background_tasks.add_task(_run_experiment, job_id, req)
    return {
        "job_id":  job_id,
        "status":  "queued",
        "message": f"Experiment queued. Poll GET /status/{job_id}",
        "docs":    f"GET /results/{job_id} when done",
    }


@app.get("/status/{job_id}", response_model=JobStatus)
async def get_status(job_id: str):
    """Poll job status: queued | running | done | error"""
    if job_id not in _jobs:
        raise HTTPException(404, f"Job '{job_id}' not found")
    return JobStatus(**_jobs[job_id])


@app.get("/results/{job_id}")
async def get_results(job_id: str):
    """Get results for a completed job."""
    if job_id not in _jobs:
        raise HTTPException(404, f"Job '{job_id}' not found")
    job = _jobs[job_id]
    if job["status"] == "error":
        raise HTTPException(500, f"Job failed: {job['error']}")
    if job["status"] != "done":
        raise HTTPException(202, f"Job still {job['status']}: {job.get('progress')}")
    return _results[job_id]


@app.get("/jobs")
async def list_jobs():
    """List all jobs and their status."""
    return [
        {
            "job_id":     j["job_id"],
            "status":     j["status"],
            "env":        j["env"],
            "recogniser": j["recogniser"],
            "created":    j["created"],
            "progress":   j.get("progress"),
        }
        for j in _jobs.values()
    ]


@app.delete("/jobs/{job_id}")
async def delete_job(job_id: str):
    """Delete a job and its results."""
    if job_id not in _jobs:
        raise HTTPException(404, f"Job '{job_id}' not found")
    with _lock:
        _jobs.pop(job_id, None)
        _results.pop(job_id, None)
    return {"deleted": job_id}


@app.get("/domains")
async def list_domains():
    """List available domains."""
    return {
        "tabular": ["GridOpen","GridMaze","FourRooms","BlocksWorld","Hanoi","SkGrid"],
        "pddlgym": ["Blocks"],
        "pddl_pereira": [
            "blocks-world","easy-ipc-grid","logistics","depots","driverlog",
            "ferry","kitchen","campus","zeno-travel","rovers","satellite",
            "miconic","dwr","sokoban","intrusion-detection",
        ],
        "notes": {
            "pddl_pereira": "All 15 Pereira 2020 domains — use with Landmark-hgc-JAR or Landmark-hgc",
            "pddlgym":      "Requires pddlgym installed",
        }
    }


@app.get("/recognisers")
async def list_recognisers():
    """List available recognisers, modes and extractors."""
    return {
        "Landmark": {
            "modes":      ["hgc", "huniq", "filter"],
            "extractors": ["BFS", "RPG"],
            "notes":      "Pure Python — tabular domains",
        },
        "Landmark-JAR": {
            "modes":      ["hgc", "huniq", "filter"],
            "extractors": ["JAR"],
            "notes":      "Exact Paper 1 — requires pddl_dataset",
        },
        "GRAQL": {
            "modes":      ["kl", "maxutil", "dp"],
            "extractors": ["BFS"],
            "notes":      "Q-learning — all domains",
        },
        "Random": {
            "modes":      [],
            "extractors": [],
            "notes":      "Baseline",
        },
    }


@app.get("/health")
async def health():
    """Health check."""
    return {
        "status":    "ok",
        "jobs_total": len(_jobs),
        "jobs_done":  sum(1 for j in _jobs.values() if j["status"] == "done"),
        "jobs_running": sum(1 for j in _jobs.values() if j["status"] == "running"),
    }


@app.get("/")
async def root():
    """Redirect to dashboard."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/dashboard")


@app.get("/dashboard")
async def dashboard():
    """Serve the web dashboard."""
    import os
    from fastapi.responses import HTMLResponse
    # Look for dashboard.html next to this file
    here = os.path.dirname(os.path.abspath(__file__))
    paths = [
        os.path.join(here, "dashboard.html"),
        os.path.join(here, "..", "dashboard.html"),
        os.path.join(here, "..", "..", "dashboard.html"),
        "dashboard.html",
    ]
    for p in paths:
        if os.path.exists(p):
            return HTMLResponse(content=open(p, encoding="utf-8").read())
    # Fallback: minimal page with link to docs
    return HTMLResponse(content="""
    <html><body style="background:#080c10;color:#c9d1d9;font-family:monospace;padding:40px">
    <h2 style="color:#00d4aa">GR Benchmark API</h2>
    <p>dashboard.html not found. Place it next to server/api.py</p>
    <p><a href="/docs" style="color:#0088ff">→ Swagger Docs</a></p>
    </body></html>""")


@app.get("/api")
async def api_info():
    return {
        "name":    "Goal Recognition Benchmark API",
        "version": "1.0.0",
        "docs":    "/docs",
        "dashboard": "/dashboard",
        "health":  "/health",
        "endpoints": [
            "POST /run",
            "GET  /status/{job_id}",
            "GET  /results/{job_id}",
            "GET  /jobs",
            "DELETE /jobs/{job_id}",
            "GET  /domains",
            "GET  /recognisers",
            "GET  /health",
        ],
    }


# ── Paper 1 full experiment endpoint ─────────────────────────────────────────

class Paper1Request(BaseModel):
    jar_path:     str           = "goalrecognizer1.2.jar"
    pddl_dataset: str           = "graql_aaai/goal-plan-recognition-dataset"
    domains:      List[str]     = Field(default_factory=lambda: ["blocks-world"])
    modes:        List[str]     = Field(default_factory=lambda: ["hgc","huniq","filter"])
    max_per_obs:  int           = Field(20, ge=1, le=246)
    theta:        float         = Field(0.0, ge=0.0, le=1.0)
    theta_sweep:  bool          = False
    output:       str           = "results/paper1"


PDDL_DOMAINS = [
    "blocks-world", "easy-ipc-grid", "logistics", "depots",
    "driverlog", "ferry", "kitchen", "campus", "zeno-travel",
    "rovers", "satellite", "miconic", "dwr", "sokoban",
    "intrusion-detection",
]


@app.get("/domains/paper1")
async def list_paper1_domains():
    """List all 15 Pereira 2020 dataset domains."""
    return {"domains": PDDL_DOMAINS}


@app.post("/run/paper1", status_code=202)
async def submit_paper1(req: Paper1Request, background_tasks: BackgroundTasks):
    """
    Submit a full Paper 1 replication experiment.
    Runs JAR on all selected domains × modes × obs levels.
    """
    job_id = "p1-" + str(uuid.uuid4())[:6]
    with _lock:
        _jobs[job_id] = {
            "job_id":     job_id,
            "status":     "queued",
            "env":        f"{len(req.domains)} domains",
            "recogniser": f"JAR-{'+'.join(req.modes)}",
            "created":    time.time(),
            "finished":   None,
            "error":      None,
            "progress":   "Queued",
            "type":       "paper1",
        }
    background_tasks.add_task(_run_paper1, job_id, req)
    return {
        "job_id":  job_id,
        "status":  "queued",
        "message": f"Paper 1 experiment queued ({len(req.domains)} domains)",
        "domains": req.domains,
    }


def _run_paper1(job_id: str, req: Paper1Request):
    """Run Paper 1 full experiment in background."""
    import os, sys
    from pathlib import Path

    with _lock:
        _jobs[job_id]["status"]   = "running"
        _jobs[job_id]["progress"] = "Starting JAR experiments..."

    try:
        from gr_benchmark.recognisers.landmark_jar import run_jar_domain

        thetas = [0.0, 0.1, 0.2, 0.3, 0.5] if req.theta_sweep else [req.theta]
        all_results = {}
        total = len(req.domains)

        for di, domain in enumerate(req.domains):
            with _lock:
                _jobs[job_id]["progress"] = f"Domain {di+1}/{total}: {domain}"

            domain_dir = os.path.join(req.pddl_dataset, domain)
            if not Path(domain_dir).exists():
                continue

            domain_results = {}
            for theta in thetas:
                r = run_jar_domain(
                    domain_name = domain,
                    domain_dir  = domain_dir,
                    jar_path    = req.jar_path,
                    modes       = req.modes,
                    max_per_obs = req.max_per_obs,
                    threshold   = theta,
                )
                domain_results[str(theta)] = r

            all_results[domain] = domain_results

        # Build summary table
        summary = {}
        for domain, theta_results in all_results.items():
            summary[domain] = {}
            for theta, mode_results in theta_results.items():
                summary[domain][theta] = {}
                for mode, obs_data in mode_results.items():
                    total_c = sum(d.get("correct",0) for d in obs_data.values())
                    total_n = sum(d.get("total",  0) for d in obs_data.values())
                    by_obs  = {
                        str(int(float(k)*100)): {
                            "accuracy": round(d.get("correct",0)/d.get("total",1), 3),
                            "n": d.get("total", 0),
                        }
                        for k, d in obs_data.items()
                    }
                    summary[domain][theta][mode] = {
                        "overall":  round(total_c / max(total_n, 1), 3),
                        "by_obs":   by_obs,
                        "n":        total_n,
                    }

        # Save
        os.makedirs(req.output, exist_ok=True)
        import json
        out_path = os.path.join(req.output, f"paper1_{job_id}.json")
        with open(out_path, "w") as f:
            json.dump({"job_id": job_id, "summary": summary}, f, indent=2)

        with _lock:
            _results[job_id] = {
                "job_id":   job_id,
                "type":     "paper1",
                "domains":  req.domains,
                "modes":    req.modes,
                "summary":  summary,
                "saved_to": out_path,
            }
            _jobs[job_id]["status"]   = "done"
            _jobs[job_id]["finished"] = time.time()
            _jobs[job_id]["progress"] = f"Complete — {len(all_results)} domains"

    except Exception as ex:
        with _lock:
            _jobs[job_id]["status"]   = "error"
            _jobs[job_id]["error"]    = str(ex)
            _jobs[job_id]["finished"] = time.time()
            _jobs[job_id]["progress"] = f"Error: {ex}"