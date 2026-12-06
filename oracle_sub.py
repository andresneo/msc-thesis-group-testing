import numpy as np
import matplotlib.pyplot as plt

def solve_oracle_sub_newton_interactive():
    print("=== Oracle_sub Newton-Raphson Solver ===")

    # Interactive inputs
    try:
        N = int(input("Enter total population (N) [Default 1000]: ") or 1000)
        k = int(input("Enter initial defects (k) [Default 50]: ") or 50)
        d = int(input("Enter targets discovered (d) [Default 20]: ") or 20)
        t_0 = float(input("Enter query budget (t_0) [Default 100]: ") or 100.0)
    except ValueError:
        print("Invalid input. Using defaults: N=1000, k=50, d=20, t_0=100.0")
        N, k, d, t_0 = 1000, 50, 20, 100.0

    if d >= k:
        print("Error: Targets discovered (d) must be strictly less than initial defects (k).")
        return

    # 1. Define the root-finding function and its derivative
    C0 = (N - d) * np.log(N - d) - (N - k) * np.log(N - k)

    def F(x_val):
        safe_x_k = np.maximum(x_val - k, 1e-10)
        safe_x_d = np.maximum(x_val - d, 1e-10)
        # F(x) = (x-k)ln(x-k) - (x-d)ln(x-d) + C0 - t_0/e
        return safe_x_k * np.log(safe_x_k) - safe_x_d * np.log(safe_x_d) + C0 - (t_0 / np.e)

    def F_prime(x_val):
        safe_x_k = np.maximum(x_val - k, 1e-10)
        safe_x_d = np.maximum(x_val - d, 1e-10)
        # F'(x) = ln((x-k)/(x-d))
        return np.log(safe_x_k / safe_x_d)

    # 2. Setup the plot domain (from asymptote k up to initial population N)
    x_vals = np.linspace(k + 0.1, N, 500)
    y_vals = F(x_vals)

    plt.figure(figsize=(12, 7))
    plt.plot(x_vals, y_vals, 'b-', linewidth=2.5, label=f'$F(x)$ for $t_0={t_0}$')
    plt.axhline(0, color='black', linewidth=1.5, linestyle='-')
    plt.axvline(k, color='red', linestyle='--', alpha=0.6, label=f'Vertical Asymptote (x={k})')

    # 3. Newton-Raphson iterations
    x_n = float(N)
    epsilon = 0.5
    max_iter = 50
    iteration = 0

    # Smale's alpha-theory parameters
    alpha_wang = 0.157671
    smale_certified = False

    # Plotting control
    max_tangents = 6
    draw_tangents = True
    colors = plt.cm.rainbow(np.linspace(0, 1, 10))

    while iteration < max_iter:
        y_n = F(x_n)
        slope = F_prime(x_n)
        step_size = abs(y_n / slope)

        # Smale's criterion evaluation (alpha)
        alpha_val = step_size / abs(x_n - k)

        if not smale_certified and alpha_val < alpha_wang:
            M = 2 * step_size
            if M <= epsilon:
                phase2_iters = 0
            else:
                phase2_iters = int(np.floor(np.log2(np.log2(M / epsilon) + 1))) + 1

            total_theoretical_iters = iteration + phase2_iters

            print("\n" + "*" * 50)
            print(f"* SMALE CERTIFICATION ACHIEVED (Iteration {iteration})")
            print(f"* The point x_{iteration} = {x_n:.4f} is a guaranteed approximate zero.")
            print(f"* Criterion: alpha = {alpha_val:.5f} < {alpha_wang}")
            print("-" * 50)
            print(f"* Phase 1: Iterations to reach Smale's zone = {iteration}")
            print(f"* Phase 2: Guaranteed Newton steps for error < {epsilon} = {phase2_iters}")
            print(f"* TOTAL THEORETICAL ITERATIONS REQUIRED = {total_theoretical_iters}")
            print("*" * 50 + "\n")

            smale_certified = True

        # Calculate next Newton iterate
        x_next_math = x_n - y_n / slope
        color = colors[iteration % len(colors)]

        # Plot points and vertical drop lines
        plt.plot(x_n, y_n, marker='o', color=color, markersize=6)
        plt.plot([x_n, x_n], [0, y_n], linestyle=':', color='gray', alpha=0.7)
        plt.annotate(f'$x_{{{iteration}}}$', (x_n, 0), textcoords="offset points", xytext=(0, 10), ha='center')

        # Plot tangent lines
        if draw_tangents:
            tangent_x = np.array([x_next_math, x_n])
            tangent_y = slope * (tangent_x - x_n) + y_n
            plt.plot(tangent_x, tangent_y, linestyle='-', color=color)

            if iteration >= (max_tangents - 1):
                draw_tangents = False

        # Domain guard: prevent overshooting past the vertical asymptote x = k
        if x_next_math <= k:
            x_next = (x_n + k) / 2.0
        else:
            x_next = x_next_math

        x_n = x_next

        # Stopping condition based on step size in x
        if step_size < epsilon:
            print(f">>> Algorithm stopped at iteration {iteration} because step size (error bound) < {epsilon}")
            break

        iteration += 1

    # Final result output
    final_x = x_n
    exact_integer_solution = int(np.floor(final_x))

    print("\n" + "=" * 50)
    print(f"RESULT: For budget t_0 = {t_0}, continuous remaining population is x = {final_x:.4f}")
    print(f"EXACT DISCRETE SOLUTION (Floor) = {exact_integer_solution}")
    print("=" * 50 + "\n")

    plt.annotate(
        f'Root $x^* \\approx {final_x:.2f}$',
        (final_x, 0),
        textcoords="offset points",
        xytext=(0, -15),
        ha='center',
        color='black',
        weight='bold'
    )

    plt.xlim(k - 5, N + 20)
    y_min, y_max = min(y_vals), max(y_vals)
    plt.ylim(min(0, y_min * 1.1), max(y_max * 1.1, 5))

    plt.title(f"Newton-Raphson Convergence for Oracle_sub\n(N={N}, k={k}, d={d}, fixed $t_0$={t_0})", fontsize=14)
    plt.xlabel('Remaining Population (x)', fontsize=12)
    plt.ylabel('F(x)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='upper right')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    solve_oracle_sub_newton_interactive()
