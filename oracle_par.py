\section{Newton--Raphson Solver for \texttt{oracle\_par}}
\label{app:newton_par}
This interactive Newton--Raphson solver and visualizer computes the expected number of discovered red items $d$ after $t_0$ queries under the continuous \texttt{oracle\_par} ODE model, evaluates Smale's $\alpha$-criterion to certify quadratic convergence, and plots the tangent iterations.

\begin{minted}{python}
import numpy as np
import matplotlib.pyplot as plt

def solve_oracle_par_newton_interactive():
    print("=== Oracle_par Newton-Raphson Solver ===")

    # Interactive inputs
    try:
        N = int(input("Enter total population (N) [Default 1000]: ") or 1000)
        k = int(input("Enter initial defects (k) [Default 50]: ") or 50)
        t_0 = float(input("Enter target queries (t_0) [Default 20]: ") or 20.0)
    except ValueError:
        print("Invalid input. Using default values: N=1000, k=50, t_0=20")
        N, k, t_0 = 1000, 50, 20.0

    # 1. Define the root-finding function and its derivative
    C0 = (N - k) * np.log(k)

    def F(d_val):
        safe_d = np.minimum(d_val, k - 1e-10)
        return safe_d + C0 + (k - N) * np.log(k - safe_d) - t_0

    def F_prime(d_val):
        safe_d = np.minimum(d_val, k - 1e-10)
        return 1 + (N - k) / (k - safe_d)

    # 2. Setup the plot domain
    d_vals = np.linspace(0, k - 0.01, 500)
    y_vals = F(d_vals)

    plt.figure(figsize=(12, 7))
    plt.plot(d_vals, y_vals, 'b-', linewidth=2.5, label=f'$F(d)$ for $t_0={t_0}$')
    plt.axhline(0, color='black', linewidth=1.5, linestyle='-')
    plt.axvline(k, color='red', linestyle='--', alpha=0.6, label=f'Vertical Asymptote (k={k})')

    # 3. Newton-Raphson iterations
    d_n = k - 0.2
    epsilon = 0.5  # Tolerance for exact integer rounding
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
        y_n = F(d_n)
        slope = F_prime(d_n)

        # Smale's criterion evaluation (alpha)
        alpha_val = abs(y_n / (N - d_n))

        if not smale_certified and alpha_val < alpha_wang:
            beta_val = abs(y_n / slope)
            M = 2 * beta_val

            if M <= epsilon:
                phase2_iters = 0
            else:
                phase2_iters = int(np.floor(np.log2(np.log2(M / epsilon) + 1))) + 1

            total_theoretical_iters = iteration + phase2_iters

            print("\n" + "*" * 50)
            print(f"* SMALE CERTIFICATION ACHIEVED (Iteration {iteration})")
            print(f"* The point d_{iteration} = {d_n:.4f} is a guaranteed approximate zero.")
            print(f"* Criterion: alpha = {alpha_val:.5f} < {alpha_wang}")
            print("-" * 50)
            print(f"* Phase 1: Iterations to reach Smale's zone = {iteration}")
            print(f"* Phase 2: Guaranteed Newton steps for error < {epsilon}
