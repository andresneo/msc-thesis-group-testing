import math
from collections import deque

# Solves the implicit ODE update for oracle_sub using Newton-Raphson
def solve_sub_newton(N, k, t, tol=1e-6):
    if k < 1e-5:
        return float(k)
    if N <= k:
        return float(N)

    C = (N - k) * math.log(N - k) - N * math.log(N) + (t / math.e)
    x = max(k + 1.0, N - t * math.e)

    for _ in range(50):
        if x <= k:
            x = k + 1e-5
        dfx = math.log((x - k) / x)
        if abs(dfx) < 1e-12:
            return x
        fx = (x - k) * math.log(x - k) - x * math.log(x) - C
        x_new = x - fx / dfx
        if abs(x_new - x) < tol:
            return x_new
        x = x_new

    return x

# Builds the ODE reachability tree via BFS and stops once N <= k
def shortest_path_ode(N_start, k_start, t):
    alpha = math.exp(-1.0 / math.e)
    queue = deque([(0, float(N_start), float(k_start), [])])

    while queue:
        depth, N, k, path_list = queue.popleft()

        # Success condition: by BFS, the first state reaching N <= k is optimal
        if N <= k + 0.1:
            total_time = depth * t

            # Compress repeated actions (e.g., ['SUB', 'SUB'] -> 'SUB x2')
            compact_path = []
            if path_list:
                current_action = path_list[0]
                count = 1
                for action in path_list[1:]:
                    if action == current_action:
                        count += 1
                    else:
                        compact_path.append(f"{current_action} x{count}" if count > 1 else current_action)
                        current_action = action
                        count = 1
                compact_path.append(f"{current_action} x{count}" if count > 1 else current_action)

            final_route = " -> ".join(compact_path) if compact_path else "None"

            print("Optimal Path Found")
            print(f"Total Queries (Time): ~{total_time}")
            print(f"Route: {final_route}")
            print(f"Final State: N={N:.2f}, k={k:.2f}")
            return

        # ONE branch
        N_one = max(k, N - t)
        k_one = max(0.0, k - t * (k / N)) if N > 0 else k
        queue.append((depth + 1, N_one, k_one, path_list + ["ONE"]))

        # SUB branch (with tree pruning below c_stop)
        c_stop = k / (1.0 - alpha)
        if N > c_stop:
            N_sub = solve_sub_newton(N, k, t)
            queue.append((depth + 1, N_sub, k, path_list + ["SUB"]))

# Example execution (each step represents t queries)
shortest_path_ode(N_start=50, k_start=10, t=5)
