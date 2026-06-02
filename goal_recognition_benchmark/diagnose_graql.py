from gr_benchmark.environments import make_open_grid, ObservationGenerator
from gr_benchmark.recognisers  import GRAQLRecogniser

env      = make_open_grid(5)
goal_set = [(4,4), (0,4), (4,0), (2,2)]

graql = GRAQLRecogniser(env, measure='maxutil', n_episodes=5000)
graql.train('grid_nav', goal_set)

# True path actions for (0,0) -> (4,4): DOWN x4, RIGHT x4
test_pairs = [
    ((0,0), 1),
    ((1,0), 1),
    ((2,0), 1),
    ((3,0), 1),
    ((4,0), 3),
    ((4,1), 3),
    ((4,2), 3),
    ((4,3), 3),
]

action_names = ["U","D","L","R"]

print("Raw Q-values for each (state, action) under each goal:")
print(f"{'state,action':<18}  {'Q(4,4)':>8}  {'Q(0,4)':>8}  {'Q(4,0)':>8}  {'Q(2,2)':>8}")
for state, action in test_pairs:
    aname = action_names[action]
    vals  = {g: round(graql.q_tables[g].get((state, action), 0.0), 4) for g in goal_set}
    label = str(state) + "," + aname
    print(f"  {label:<16}  {vals[(4,4)]:>8}  {vals[(0,4)]:>8}  {vals[(4,0)]:>8}  {vals[(2,2)]:>8}")

print()
print("Sum of Q-values along true path per goal:")
for g in goal_set:
    total = sum(graql.q_tables[g].get((s, a), 0.0) for s, a in test_pairs)
    print(f"  goal {g}: raw sum = {total:.6f}")

print()
print("Max Q-value in each Q-table:")
for g in goal_set:
    q = graql.q_tables[g]
    if q:
        max_val = max(q.values())
        max_key = max(q, key=q.get)
        print(f"  goal {g}: max Q = {max_val:.6f} at {max_key}")
    else:
        print(f"  goal {g}: EMPTY Q-table!")

print()
print("Q-values at state (4,3) — one step from (4,4):")
state = (4,3)
for g in goal_set:
    q = graql.q_tables[g]
    vals = {action_names[a]: round(q.get((state, a), 0.0), 4) for a in range(4)}
    print(f"  goal {g}: {vals}")