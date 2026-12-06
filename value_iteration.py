import math

# Hypergeometric probability of drawing an all-white batch of size s
def prob_white_batch(N, k, s):
    if N - k < s:
        return 0.0
    return math.comb(N - k, s) / math.comb(N, s)

# Solves the Memoryless Group Testing MDP using Value Iteration
def solve_group_testing_vi(max_N, max_k, epsilon=1e-6):
    V = {}
    policy = {}

    # Initialize valid states to zero
    for n in range(1, max_N + 1):
        for k in range(0, min(n, max_k) + 1):
            V[(n, k)] = 0.0
            policy[(n, k)] = "END"

    iteration = 0
    while True:
        delta = 0
        V_new = V.copy()

        for n in range(1, max_N + 1):
            for k in range(1, min(n, max_k) + 1):
                # Base case: if population equals number of red items, we are done
                if n == k:
                    V_new[(n, k)] = 0.0
                    policy[(n, k)] = "DONE"
                    continue

                # Action: ONE
                p_white_one = prob_white_batch(n, k, 1)
                p_red_one = 1.0 - p_white_one

                # .get() avoids KeyError if a future state (e.g., n-1 < k) does not exist
                q_one = 1.0 + p_white_one * V.get((n - 1, k), 0.0) + p_red_one * V.get((n - 1, k - 1), 0.0)

                # Action: SUB(s)
                q_sub = float('inf')
                best_s = -1
                p_single_white = prob_white_batch(n, k, 1)

                if p_single_white > 0 and n > 2:
                    # Optimal heuristic batch size for oracle_sub
                    n_star = math.floor(-1.0 / math.log(p_single_white))
                    s = max(2, min(n - 1, n_star))

                    p_white_s = prob_white_batch(n, k, s)
                    p_mixed_s = 1.0 - p_white_s

                    # Memoryless: if mixed, return to the current state (n, k)
                    q_sub = 1.0 + p_white_s * V.get((n - s, k), 0.0) + p_mixed_s * V.get((n, k), 0.0)
                    best_s = s

                # Bellman update
                if q_one <= q_sub:
                    V_new[(n, k)] = q_one
                    policy[(n, k)] = "ONE"
                else:
                    V_new[(n, k)] = q_sub
                    policy[(n, k)] = f"SUB({best_s})"

                # Track maximum value change to determine convergence
                delta = max(delta, abs(V_new[(n, k)] - V[(n, k)]))

        V = V_new
        iteration += 1

        # Stop condition
        if delta < epsilon:
            break

    return V, policy, iteration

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

    # Compress repeated actions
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
V, policy, total_iters = solve_group_testing_vi(N_test, k_test)

# Baseline using only oracle ONE
only_oracle_one = k_test * (N_test + 1) / (k_test + 1)
print(f"Expected cost using only oracle ONE: {only_oracle_one:.3f} steps")
print(f"Expected minimum cost for V({N_test},{k_test}) = {V[(N_test, k_test)]:.3f}")
print_ideal_path(N_test, k_test, policy)
