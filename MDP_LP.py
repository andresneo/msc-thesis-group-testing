import math
import gurobipy as gp
from gurobipy import GRB

# Hypergeometric probability of drawing an all-white batch of size s
def prob_white_batch(N, k, s):
    if N - k < s:
        return 0.0
    return math.comb(N - k, s) / math.comb(N, s)

# Solves the Memoryless Group Testing MDP using Linear Programming (Gurobi)
def solve_group_testing_lp(max_N, max_k):
    m = gp.Model("GroupTesting_MDP_LP")
    m.setParam('OutputFlag', 0)  # Mute Gurobi logging for clean output

    # Decision variables V(n, k) >= 0 for non-terminal states (n > k)
    states = [(n, k) for n in range(1, max_N + 1) for k in range(1, min(n, max_k) + 1) if n > k]
    V = m.addVars(states, vtype=GRB.CONTINUOUS, lb=0.0, name="V")

    # Helper function to handle terminal and boundary states
    def get_V(n, k):
        if n == k or k > n or k == 0:
            return 0.0
        return V[n, k]

    # Objective: maximize the sum of all state values
    m.setObjective(gp.quicksum(V[n, k] for n, k in states), GRB.MAXIMIZE)

    # Constraints (Bellman upper bounds)
    for n, k in states:
        # Action: ONE
        p_white_one = prob_white_batch(n, k, 1)
        p_red_one = 1.0 - p_white_one
        cost_one = 1.0 + p_white_one * get_V(n - 1, k) + p_red_one * get_V(n - 1, k - 1)
        m.addConstr(V[n, k] <= cost_one, name=f"ONE_{n}_{k}")

        # Action: SUB(s)
        p_single_white = prob_white_batch(n, k, 1)
        if p_single_white > 0 and n > 2:
            n_star = math.floor(-1.0 / math.log(p_single_white))
            s = max(2, min(n - 1, n_star))

            p_white_s = prob_white_batch(n, k, s)
            p_mixed_s = 1.0 - p_white_s

            # Memoryless policy: if mixed, return to state (n, k)
            cost_sub = 1.0 + p_white_s * get_V(n - s, k) + p_mixed_s * V[n, k]
            m.addConstr(V[n, k] <= cost_sub, name=f"SUB_{n}_{k}")

    m.optimize()

    if m.Status == GRB.OPTIMAL:
        return {(n, k): V[n, k].X for n, k in states}
    else:
        raise Exception("Model did not find an optimal solution.")

# Extracts the optimal policy from the LP solution
def extract_lp_policy(V, max_N, max_k):
    policy = {}
    for n in range(1, max_N + 1):
        for k in range(0, min(n, max_k) + 1):
            if n == k:
                policy[(n, k)] = "DONE"
                continue
            if k == 0 or k > n:
                continue

            # Action: ONE
            p_white_one = prob_white_batch(n, k, 1)
            p_red_one = 1.0 - p_white_one
            q_one = 1.0 + p_white_one * V.get((n - 1, k), 0.0) + p_red_one * V.get((n - 1, k - 1), 0.0)

            # Action: SUB(s)
            q_sub = float('inf')
            best_s = -1
            p_single_white = prob_white_batch(n, k, 1)

            if p_single_white > 0 and n > 2:
                n_star = math.floor(-1.0 / math.log(p_single_white))
                s = max(2, min(n - 1, n_star))
                p_white_s = prob_white_batch(n, k, s)
                p_mixed_s = 1.0 - p_white_s
                q_sub = 1.0 + p_white_s * V.get((n - s, k), 0.0) + p_mixed_s * V.get((n, k), 0.0)
                best_s = s

            # Compare actions
            if q_one <= q_sub + 1e-6:
                policy[(n, k)] = "ONE"
            else:
                policy[(n, k)] = f"SUB({best_s})"

    return policy

# Simulates the ideal path (every sampled batch is all-white)
def print_ideal_path(N, k, policy):
    path = []
    current_N = N

    while current_N > k:
        action = policy.get((current_N, k), "DONE")
        if action == "DONE":
            break
        path.append(action)

        if action == "ONE":
            current_N -= 1
        elif action.startswith("SUB"):
            batch_size = int(action[4:-1])
            current_N -= batch_size

    if not path:
        print(f"\nIdeal Path for N={N}, k={k}: DONE (0 queries)")
        return

    compact_path = []
    current_action = path[0]
    count = 1
    total_queries = len(path)

    for i in range(1, len(path)):
        if path[i] == current_action:
            count += 1
        else:
            compact_path.append(f"{current_action} x{count}" if count > 1 else current_action)
            current_action = path[i]
            count = 1

    compact_path.append(f"{current_action} x{count}" if count > 1 else current_action)

    print(f"\nIdeal Path for N={N}, k={k}:")
    print(" -> ".join(compact_path))
    print(f"Total ideal queries: {total_queries}")

# Example execution
N_test = 50
k_test = 10
results_lp = solve_group_testing_lp(N_test, k_test)
lp_policy = extract_lp_policy(results_lp, N_test, k_test)

print(f"Gurobi LP Expected minimum cost for V({N_test},{k_test}) = {results_lp[(N_test, k_test)]:.3f}")
print_ideal_path(N_test, k_test, lp_policy)
