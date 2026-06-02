# diagnose_pddl.py — run this FIRST to see exactly where things break
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

def diagnose(tar_path: str):
    print(f"\n{'='*60}")
    print(f"  Diagnosing: {Path(tar_path).name}")
    print(f"{'='*60}")

    # Step 1: parse
    import tarfile, tempfile
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(tar_path, "r:bz2") as tf:
            tf.extractall(tmp)
        tmp = Path(tmp)
        domain_text   = (list(tmp.rglob("domain.pddl"))  or [None])[0]
        problem_text  = (list(tmp.rglob("template.pddl")) or [None])[0]
        hyps_text     = (list(tmp.rglob("hyps.dat"))      or [None])[0]
        obs_text      = (list(tmp.rglob("obs.dat"))        or [None])[0]
        real_text     = (list(tmp.rglob("real_hyp.dat"))   or [None])[0]

        domain_src  = open(domain_text).read()
        problem_src = open(problem_text).read()
        hyps_src    = open(hyps_text).read()
        obs_src     = open(obs_text).read()
        real_src    = open(real_text).read()

    print(f"\n  [1] Raw files read ({time.time()-t0:.2f}s)")
    print(f"      obs.dat ({obs_src.count(chr(10))+1} lines):")
    for line in obs_src.strip().splitlines()[:3]:
        print(f"        {line}")
    print(f"      hyps.dat ({hyps_src.count(chr(10))+1} goals):")
    print(f"        {hyps_src.splitlines()[0][:80]}")
    print(f"      real_hyp: {real_src.strip()[:80]}")

    # Step 2: parse domain
    t0 = time.time()
    from gr_benchmark.pddl_parser import parse_domain, parse_problem, ground
    import re
    if "<HYPOTHESIS>" in problem_src:
        facts_line = re.findall(r'\([^()]+\)', hyps_src.splitlines()[0])
        problem_src = problem_src.replace("<HYPOTHESIS>", "\n    ".join(facts_line))
    dom  = parse_domain(domain_src)
    prob = parse_problem(problem_src)
    print(f"\n  [2] PDDL parsed ({time.time()-t0:.3f}s)")
    print(f"      Action schemas: {len(dom['actions'])}")
    print(f"      Objects:        {len(prob['objects'])}")
    print(f"      Schema params:  {[(a.name, len(a.parameters)) for a in dom['actions'][:4]]}")

    # Step 3: ground
    t0 = time.time()
    task = ground(dom, prob)
    print(f"\n  [3] Grounded ({time.time()-t0:.3f}s)")
    print(f"      Ground operators: {len(task.operators)}")
    print(f"      Facts:            {len(task.facts)}")
    print(f"      Initial state:    {len(task.initial_state)} facts")
    print(f"      Sample ops: {[task.operators[i].name for i in range(min(3,len(task.operators)))]}")

    # Step 4: match obs to operators
    t0 = time.time()
    from gr_benchmark.environments.pddl_environment import PDDLEnvironment
    env = PDDLEnvironment(task, "test")
    obs_lines = [l.strip() for l in obs_src.splitlines() if l.strip()]
    print(f"\n  [4] Operator matching ({time.time()-t0:.3f}s)")
    matched = 0
    for obs in obs_lines[:5]:
        idx = env.op_idx_from_obs(obs)
        status = f"op[{idx}]={task.operators[idx].name}" if idx is not None else "NOT FOUND"
        print(f"      obs={obs!r:30} → {status}")
        if idx is not None: matched += 1
    print(f"      Matched {matched}/{min(5,len(obs_lines))} obs")

    # Step 5: match goals
    t0 = time.time()
    from gr_benchmark.environments.pddl_environment import _parse_goals, _norm
    goal_set  = _parse_goals(hyps_src, task.facts)
    true_goal = _parse_goals(real_src,  task.facts)
    print(f"\n  [5] Goal matching ({time.time()-t0:.3f}s)")
    print(f"      goal_set:  {len(goal_set)} goals parsed")
    print(f"      true_goal: {len(true_goal)} goals parsed")
    if goal_set:
        print(f"      sample goal: {list(list(goal_set[0])[:3])}")
    else:
        # Debug why goals didn't match
        raw = re.findall(r'\([^()]+\)', hyps_src.splitlines()[0])
        print(f"      raw hyp facts: {raw[:3]}")
        print(f"      normalised:    {[_norm(r) for r in raw[:3]]}")
        sample_task_facts = sorted(task.facts)[:5]
        print(f"      task facts:    {sample_task_facts}")
        print(f"      normalised tf: {[_norm(f) for f in sample_task_facts]}")

    # Step 6: BFS test (time-limited)
    if goal_set:
        t0 = time.time()
        goal = goal_set[0]
        from collections import deque
        q = deque([(task.initial_state, 0)])
        visited = {task.initial_state}
        found = False
        steps = 0
        while q and (time.time()-t0) < 2.0:
            state, depth = q.popleft()
            steps += 1
            if goal <= state:
                found = True; break
            if depth < 20:
                for op in task.operators:
                    if op.applicable(state):
                        nxt = op.apply(state)
                        if nxt not in visited:
                            visited.add(nxt); q.append((nxt, depth+1))
        elapsed = time.time()-t0
        print(f"\n  [6] BFS test (2s budget)")
        print(f"      States explored: {steps}  visited: {len(visited)}")
        print(f"      Goal reached:    {found}")
        print(f"      Time:            {elapsed:.2f}s")

    print(f"\n  SUMMARY:")
    print(f"    Operators:   {len(task.operators)}  {'✓' if len(task.operators) < 500 else '⚠ large'}")
    print(f"    Goals parsed: {len(goal_set)}  {'✓' if goal_set else '✗ FAILED'}")
    print(f"    Obs matched:  {matched}  {'✓' if matched > 0 else '✗ FAILED'}")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--domains", nargs="+", default=["blocks-world", "ferry"])
    args = p.parse_args()

    for domain in args.domains:
        for obs_dir in ["10", "30", "100"]:
            tars = sorted(Path(args.dataset, domain, obs_dir).glob("*.tar.bz2"))
            if tars:
                diagnose(str(tars[0]))
                break