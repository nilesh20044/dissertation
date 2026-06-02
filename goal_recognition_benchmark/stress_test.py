# stress_test.py
"""
Comprehensive stress test for the GR benchmark.
Tests correctness of: scoring, correct flag, goal ordering independence,
observation generation, recogniser consistency, and PDDLGym bridge.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import traceback

PASS = "  PASS"
FAIL = "  FAIL"
results = []

def check(name, condition, detail=""):
    status = PASS if condition else FAIL
    results.append((name, condition, detail))
    print(f"{status} | {name}" + (f" | {detail}" if detail else ""))
    return condition


# ================================================================== #
print("\n" + "="*60)
print("BLOCK 1: Core correctness — RecognitionResult")
print("="*60)

from gr_benchmark.core.recogniser import RecognitionResult

# 1.1 correct flag matches predicted_goal == true_goal
r = RecognitionResult(
    problem_id=0, recogniser="test", domain="test",
    true_goal="A", predicted_goal="A",
    goal_scores={"A": 0.8, "B": 0.2},
    correct=True, runtime_ms=1.0, observability=1.0, noise_rate=0.0
)
check("correct=True when predicted==true", r.correct == True)

r2 = RecognitionResult(
    problem_id=0, recogniser="test", domain="test",
    true_goal="A", predicted_goal="B",
    goal_scores={"A": 0.2, "B": 0.8},
    correct=False, runtime_ms=1.0, observability=1.0, noise_rate=0.0
)
check("correct=False when predicted!=true", r2.correct == False)

# 1.2 spread calculation
check("spread=1 when clear winner", r.spread() == 1)
r3 = RecognitionResult(
    problem_id=0, recogniser="test", domain="test",
    true_goal="A", predicted_goal="A",
    goal_scores={"A": 0.5, "B": 0.5},
    correct=True, runtime_ms=1.0, observability=1.0, noise_rate=0.0
)
check("spread=2 when tied", r3.spread() == 2)


# ================================================================== #
print("\n" + "="*60)
print("BLOCK 2: Random baseline sanity")
print("="*60)

from gr_benchmark.environments import make_open_grid, ObservationGenerator
from gr_benchmark.recognisers  import RandomRecogniser

env      = make_open_grid(5)
goal_set = [(4,4), (0,4), (4,0), (2,2)]
gen      = ObservationGenerator(env, seed=0)

# Run 200 episodes — expect ~25% accuracy
correct = 0
N = 200
for i in range(N):
    p  = gen.generate((0,0), (4,4), goal_set, observability=1.0, noise_rate=0.0)
    rec = RandomRecogniser(seed=i)
    r   = rec.recognise(p)
    correct += int(r.correct)

acc = correct / N
check("Random baseline ~25% (within 10%)", 0.15 <= acc <= 0.35, f"got {acc:.1%}")

# Scores always sum to 1
p  = gen.generate((0,0), (4,4), goal_set, observability=1.0)
r  = RandomRecogniser(seed=42).recognise(p)
s  = sum(r.goal_scores.values())
check("Random scores sum to 1.0", abs(s - 1.0) < 1e-6, f"sum={s:.6f}")

# Number of score entries == number of goals
check("Random scores has all goals", len(r.goal_scores) == 4, f"got {len(r.goal_scores)}")


# ================================================================== #
print("\n" + "="*60)
print("BLOCK 3: Goal ordering independence")
print("="*60)
# Critical: if true_goal is always first in goal_set, recogniser
# might appear to work even if it's just picking the first goal

from gr_benchmark.recognisers import LandmarkRecogniser, GRAQLRecogniser

env   = make_open_grid(5)
graql = GRAQLRecogniser(env, n_episodes=3000)
lm    = LandmarkRecogniser(env, mode="hgc")
gen   = ObservationGenerator(env, seed=42)

goal_sets_by_true_goal = {
    (4,4): [(4,4), (0,4), (4,0), (2,2)],  # true goal FIRST
    (0,4): [(4,4), (0,4), (4,0), (2,2)],  # true goal SECOND
    (4,0): [(4,4), (0,4), (4,0), (2,2)],  # true goal THIRD
    (2,2): [(4,4), (0,4), (4,0), (2,2)],  # true goal LAST
}

graql.train("grid", [(4,4),(0,4),(4,0),(2,2)])

graql_acc_by_pos = {}
lm_acc_by_pos    = {}

for true_goal, gs in goal_sets_by_true_goal.items():
    pos = gs.index(true_goal)
    g_correct = 0
    l_correct = 0
    for seed in range(30):
        p  = gen.generate((0,0), true_goal, gs, observability=1.0, noise_rate=0.0)
        rg = graql.recognise(p)
        rl = lm.recognise(p)
        g_correct += int(rg.correct)
        l_correct += int(rl.correct)
    graql_acc_by_pos[pos] = g_correct / 30
    lm_acc_by_pos[pos]    = l_correct / 30

print(f"  GRAQL accuracy by true_goal position in list:")
for pos, acc in sorted(graql_acc_by_pos.items()):
    print(f"    Position {pos}: {acc:.1%}")

print(f"  Landmark accuracy by true_goal position in list:")
for pos, acc in sorted(lm_acc_by_pos.items()):
    print(f"    Position {pos}: {acc:.1%}")

# Check: accuracy should NOT be systematically highest at position 0
graql_pos0_bias = graql_acc_by_pos[0] - np.mean(list(graql_acc_by_pos.values()))
lm_pos0_bias    = lm_acc_by_pos[0]    - np.mean(list(lm_acc_by_pos.values()))

check("GRAQL not biased to position 0 (bias < 20%)", abs(graql_pos0_bias) < 0.20,
      f"bias={graql_pos0_bias:+.1%}")
check("Landmark not biased to position 0 (bias < 20%)", abs(lm_pos0_bias) < 0.20,
      f"bias={lm_pos0_bias:+.1%}")


# ================================================================== #
print("\n" + "="*60)
print("BLOCK 4: Predicted goal matches argmax of scores")
print("="*60)

for seed in range(50):
    p  = gen.generate((0,0), (4,4), [(4,4),(0,4),(4,0),(2,2)], observability=0.5)
    for rec in [graql, lm, RandomRecogniser(seed=seed)]:
        r         = rec.recognise(p)
        best_key  = max(r.goal_scores, key=r.goal_scores.get)
        predicted = r.predicted_goal
        # predicted_goal should match argmax of goal_scores
        if best_key != str(predicted) and best_key != predicted:
            check(f"predicted matches argmax [{rec.name} seed {seed}]", False,
                  f"predicted={predicted} argmax={best_key}")
            break
    else:
        continue
    break
else:
    check("predicted always matches argmax (50 episodes)", True)


# ================================================================== #
print("\n" + "="*60)
print("BLOCK 5: correct flag computed from actual comparison")
print("="*60)

mismatches = 0
for seed in range(100):
    p  = gen.generate((0,0), (4,4), [(4,4),(0,4),(4,0),(2,2)], observability=0.5)
    r  = graql.recognise(p)
    # Manually recompute correct
    manual_correct = (str(r.predicted_goal) == str(r.true_goal) or
                      r.predicted_goal == r.true_goal)
    if r.correct != manual_correct:
        mismatches += 1

check("correct flag matches manual comparison (100 eps)", mismatches == 0,
      f"{mismatches} mismatches found")


# ================================================================== #
print("\n" + "="*60)
print("BLOCK 6: Observation generator — observations follow true goal")
print("="*60)

# Observations should trace a path TOWARD the true goal, not random
for true_goal in [(4,4), (0,4), (4,0)]:
    p = gen.generate((0,0), true_goal, [(4,4),(0,4),(4,0),(2,2)],
                     observability=1.0, noise_rate=0.0)
    obs_list = p.observations.observations

    # Last state should be true_goal (full obs, no noise)
    last_state = None
    for o in reversed(obs_list):
        if o.next_state is not None:
            last_state = o.next_state
            break
        if o.state is not None:
            last_state = o.state
            break

    check(f"Full obs ends at true_goal {true_goal}",
          last_state == true_goal, f"last_state={last_state}")

# Partial obs should have fewer observations than full
p_full    = gen.generate((0,0), (4,4), [(4,4),(0,4),(4,0),(2,2)], observability=1.0)
p_partial = gen.generate((0,0), (4,4), [(4,4),(0,4),(4,0),(2,2)], observability=0.3)
check("Partial obs has fewer obs than full",
      len(p_partial.observations) < len(p_full.observations),
      f"partial={len(p_partial.observations)} full={len(p_full.observations)}")

# Noisy obs has noise-flagged entries
p_noisy = gen.generate((0,0), (4,4), [(4,4),(0,4),(4,0),(2,2)],
                        observability=1.0, noise_rate=0.3)
n_noise = sum(1 for o in p_noisy.observations.observations if o.is_noise)
check("Noisy obs contains noise entries", n_noise > 0, f"noise count={n_noise}")


# ================================================================== #
print("\n" + "="*60)
print("BLOCK 7: Recogniser consistency — same input same output")
print("="*60)

p = gen.generate((0,0), (4,4), [(4,4),(0,4),(4,0),(2,2)], observability=1.0, noise_rate=0.0)
r1 = graql.recognise(p)
r2 = graql.recognise(p)
check("GRAQL deterministic on same input",
      r1.predicted_goal == r2.predicted_goal and r1.correct == r2.correct)

r3 = lm.recognise(p)
r4 = lm.recognise(p)
check("Landmark deterministic on same input",
      r3.predicted_goal == r4.predicted_goal and r3.correct == r4.correct)


# ================================================================== #
print("\n" + "="*60)
print("BLOCK 8: Accuracy increases with observability")
print("="*60)

obs_levels = [0.1, 0.3, 0.5, 0.7, 1.0]
graql_accs = {}
lm_accs    = {}

for obs in obs_levels:
    gc = lc = 0
    for seed in range(40):
        p  = gen.generate((0,0), (4,4), [(4,4),(0,4),(4,0),(2,2)],
                          observability=obs, noise_rate=0.0)
        gc += int(graql.recognise(p).correct)
        lc += int(lm.recognise(p).correct)
    graql_accs[obs] = gc / 40
    lm_accs[obs]    = lc / 40

print(f"  GRAQL accuracy by observability: " +
      ", ".join(f"{o:.0%}:{a:.0%}" for o, a in graql_accs.items()))
print(f"  Landmark accuracy by observability: " +
      ", ".join(f"{o:.0%}:{a:.0%}" for o, a in lm_accs.items()))

# 100% obs should be better than 10% obs
check("GRAQL improves from 10% to 100% obs",
      graql_accs[1.0] >= graql_accs[0.1],
      f"10%={graql_accs[0.1]:.0%} 100%={graql_accs[1.0]:.0%}")
check("Landmark improves from 10% to 100% obs",
      lm_accs[1.0] >= lm_accs[0.1],
      f"10%={lm_accs[0.1]:.0%} 100%={lm_accs[1.0]:.0%}")


# ================================================================== #
print("\n" + "="*60)
print("BLOCK 9: PDDLGym bridge correctness")
print("="*60)

try:
    from gr_benchmark.environments import make_pddlgym_blocks, PDDLGYM_AVAILABLE
    check("PDDLGym available", PDDLGYM_AVAILABLE)

    if PDDLGYM_AVAILABLE:
        bridge = make_pddlgym_blocks()
        states = bridge.get_all_states()
        check("PDDLGym enumerates states", len(states) > 10, f"got {len(states)}")

        # Transition test: transition should change state
        s0      = states[0]
        actions = bridge.get_valid_actions(s0)
        check("PDDLGym has valid actions", len(actions) > 0, f"got {len(actions)}")

        s1 = bridge.transition(s0, actions[0])
        check("PDDLGym transition changes state", s1 != s0, f"s0={s0[:1]} s1={s1[:1]}")

        # Plan test
        found_plan = False
        for i in range(1, min(30, len(states))):
            plan = bridge.optimal_plan(s0, states[i])
            if len(plan) >= 2:
                # Verify plan actually reaches goal
                curr = s0
                for a in plan:
                    curr = bridge.transition(curr, a)
                reaches = bridge.is_goal(curr, states[i])
                check(f"PDDLGym plan reaches goal (len={len(plan)})", reaches)
                found_plan = True
                break
        if not found_plan:
            check("PDDLGym found non-trivial plan", False, "no 2+ step plan found")

        # Goal ordering test on PDDLGym
        bridge.warm_cache(s0, states[1:5])
        pddl_goal_set = states[1:5]
        true_pddl_goal = None
        for g in pddl_goal_set:
            if len(bridge.optimal_plan(s0, g)) >= 2:
                true_pddl_goal = g
                break

        if true_pddl_goal:
            graql_pddl = GRAQLRecogniser(bridge, n_episodes=2000)
            gen_pddl   = ObservationGenerator(bridge, seed=0)

            # Test with true_goal at different positions
            pos_results = {}
            for pos in range(min(3, len(pddl_goal_set))):
                gs_reordered = list(pddl_goal_set)
                # Put true_goal at position pos
                gs_reordered.remove(true_pddl_goal)
                gs_reordered.insert(pos, true_pddl_goal)

                correct_count = 0
                for seed in range(10):
                    p  = gen_pddl.generate(s0, true_pddl_goal, gs_reordered,
                                           observability=1.0, noise_rate=0.0)
                    r  = graql_pddl.recognise(p)
                    correct_count += int(r.correct)
                pos_results[pos] = correct_count / 10

            print(f"  PDDLGym GRAQL accuracy by true_goal position: {pos_results}")
            bias = pos_results.get(0, 0) - np.mean(list(pos_results.values()))
            check("PDDLGym GRAQL not biased to position 0",
                  abs(bias) < 0.30, f"bias={bias:+.1%}")

except Exception as e:
    check("PDDLGym block ran without crash", False, str(e))
    traceback.print_exc()


# ================================================================== #
print("\n" + "="*60)
print("BLOCK 10: Blocks World environment")
print("="*60)

from gr_benchmark.environments import (
    make_3block_world, make_standard_goals_3block, ObservationGenerator
)
from gr_benchmark.recognisers import LandmarkRecogniser

bw_env = make_3block_world()
bw_start, bw_true_goal, bw_goal_set = make_standard_goals_3block()

# Plan exists
plan = bw_env.optimal_plan(bw_start, bw_true_goal)
check("Blocks World plan exists", len(plan) > 0, f"plan length={len(plan)}")

# Plan reaches goal
curr = bw_start
for a in plan:
    curr = bw_env.transition(curr, a)
check("Blocks World plan reaches goal", curr == bw_true_goal)

# Landmark recogniser works
bw_gen = ObservationGenerator(bw_env, seed=0)
bw_lm  = LandmarkRecogniser(bw_env, mode="hgc")
bw_graql = GRAQLRecogniser(bw_env, n_episodes=2000)
bw_graql.train("blocks", bw_goal_set)

bw_correct_lm = bw_correct_graql = 0
for seed in range(20):
    p  = bw_gen.generate(bw_start, bw_true_goal, bw_goal_set,
                          observability=1.0, noise_rate=0.0)
    bw_correct_lm    += int(bw_lm.recognise(p).correct)
    bw_correct_graql += int(bw_graql.recognise(p).correct)

check("Blocks World Landmark >50% at full obs",
      bw_correct_lm / 20 > 0.5, f"{bw_correct_lm/20:.0%}")
check("Blocks World GRAQL >50% at full obs",
      bw_correct_graql / 20 > 0.5, f"{bw_correct_graql/20:.0%}")

# Test goal ordering independence on Blocks World
bw_pos_results = {}
for pos in range(len(bw_goal_set)):
    gs = list(bw_goal_set)
    gs.remove(bw_true_goal)
    gs.insert(pos, bw_true_goal)
    c = 0
    for seed in range(15):
        p = bw_gen.generate(bw_start, bw_true_goal, gs,
                            observability=1.0, noise_rate=0.0)
        c += int(bw_graql.recognise(p).correct)
    bw_pos_results[pos] = c / 15

print(f"  Blocks World GRAQL accuracy by true_goal position: {bw_pos_results}")
bw_bias = bw_pos_results[0] - np.mean(list(bw_pos_results.values()))
check("Blocks World GRAQL not biased to position 0",
      abs(bw_bias) < 0.25, f"bias={bw_bias:+.1%}")


# ================================================================== #
print("\n" + "="*60)
print("STRESS TEST SUMMARY")
print("="*60)

passed = sum(1 for _, ok, _ in results if ok)
failed = sum(1 for _, ok, _ in results if not ok)
total  = len(results)

print(f"\n  {passed}/{total} checks passed")
if failed > 0:
    print(f"\n  FAILED CHECKS:")
    for name, ok, detail in results:
        if not ok:
            print(f"    FAIL | {name}" + (f" | {detail}" if detail else ""))
else:
    print("  All checks passed!")

print()