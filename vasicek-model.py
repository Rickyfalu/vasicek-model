def simulate_vasicek_paths(r0, kappa, theta, sigma, T, M, N, rng=None):
    """
    Simula N trayectorias del proceso de tasas de Vasicek usando Euler–Maruyama.
    """
    if rng is None:
        rng = np.random.default_rng()

    dt = T / M
    r = np.empty((N, M + 1))
    r[:, 0] = r0

    for k in range(M):
        z = rng.standard_normal(N)
        r[:, k + 1] = (
            r[:, k]
            + kappa * (theta - r[:, k]) * dt
            + sigma * np.sqrt(dt) * z
        )

    return r


import numpy as np

def vasicek_exact_moments(r0, kappa, theta, sigma, T):
    """
    Calcula la media y varianza exactas de r_T para el modelo de Vasicek.
    """
    mu = theta + (r0 - theta) * np.exp(-kappa * T)
    var = (sigma**2 / (2 * kappa)) * (1 - np.exp(-2 * kappa * T))
    return mu, var


def vasicek_validation(r0, kappa, theta, sigma, T, M, N, rng=None):
    """
    Valida el modelo comparando media y varianza de Monte Carlo con valores analíticos.
    """
    if rng is None:
        rng = np.random.default_rng()

    paths = simulate_vasicek_paths(r0, kappa, theta, sigma, T, M, N, rng)
    r_T = paths[:, -1]

    mu_mc = r_T.mean()
    var_mc = r_T.var(ddof=1)

    mu_exact, var_exact = vasicek_exact_moments(r0, kappa, theta, sigma, T)

    err_mu_abs = abs(mu_mc - mu_exact)
    err_mu_rel = err_mu_abs / abs(mu_exact) if mu_exact != 0 else np.nan

    err_var_abs = abs(var_mc - var_exact)
    err_var_rel = err_var_abs / abs(var_exact) if var_exact != 0 else np.nan

    return {
        "mu_mc": mu_mc,
        "var_mc": var_mc,
        "mu_exact": mu_exact,
        "var_exact": var_exact,
        "err_mu_abs": err_mu_abs,
        "err_mu_rel": err_mu_rel,
        "err_var_abs": err_var_abs,
        "err_var_rel": err_var_rel,
        "r_T": r_T,
    }

import matplotlib.pyplot as plt
from scipy.stats import norm

def plot_rT_histogram(result, bins=50):
    """
    Grafica un histograma de r_T junto a la densidad normal teórica.
    """
    r_T = result["r_T"]
    mu_exact = result["mu_exact"]
    var_exact = result["var_exact"]
    sigma_exact = np.sqrt(var_exact)

    plt.figure()
    plt.hist(r_T, bins=bins, density=True, alpha=0.5)
    x = np.linspace(r_T.min(), r_T.max(), 500)
    plt.plot(x, norm.pdf(x, loc=mu_exact, scale=sigma_exact))
    plt.xlabel("r_T")
    plt.ylabel("Densidad")
    plt.title("Histograma de r_T y densidad normal teórica")
    plt.show()


r0 = 0.03
kappa = 0.5
theta = 0.04
sigma = 0.02
T = 1.0
M = 500
N = 50000

rng = np.random.default_rng(123)

result = vasicek_validation(r0, kappa, theta, sigma, T, M, N, rng)

mu_mc = result["mu_mc"]
var_mc = result["var_mc"]
mu_exact = result["mu_exact"]
var_exact = result["var_exact"]
err_abs = result["err_mu_abs"]
err_rel = result["err_mu_rel"]

print("=== CONSIGNA 4: VALIDACIÓN NUMÉRICA DEL MODELO ===\n")
print("Parámetros:", r0, kappa, theta, sigma, T)
print("N:", N)
print("M:", M)

print("\nEstimadores Monte Carlo:")
print(" μ_MC  =", round(mu_mc, 6))
print(" σ²_MC =", round(var_mc, 6))

print("\nValores analíticos:")
print(" μ_exacta  =", round(mu_exact, 6))
print(" σ²_exacta =", round(var_exact, 6))

print("\nErrores:")
print(" Error absoluto =", round(err_abs, 6))
print(" Error relativo =", round(err_rel, 6))

plot_rT_histogram(result)


def forward_price_mc(r0, kappa, theta, sigma, T, M, K, N, rng=None):
    """
    Precio Monte Carlo de un Forward de tasa bajo Vasicek.

    Pasos:
    1) Simular N trayectorias de r_t mediante Euler–Maruyama.
    2) Aproximar la integral ∫_0^T r_s ds mediante suma discreta.
    3) Descontar el payoff (r_T − K) por exp(−∫ r_s ds).
    4) Promediar los payoffs descontados.
    """
    if rng is None:
        rng = np.random.default_rng()

    paths = simulate_vasicek_paths(r0, kappa, theta, sigma, T, M, N, rng)
    r_T = paths[:, -1]

    dt = T / M
    integral_r = dt * paths[:, :-1].sum(axis=1)
    discount = np.exp(-integral_r)

    payoff = discount * (r_T - K)

    V0 = payoff.mean()
    var_payoff = payoff.var(ddof=1)

    return V0, var_payoff, payoff


def discount_factor_mc(paths, T):
    """
    Consigna 6.
    Calcula el factor de descuento aproximado para cada trayectoria:

        D_T^{(i)} ≈ exp( - sum_{k=0}^{M-1} r_{t_k}^{(i)} Δt )

    paths: array de shape (N, M+1) con las trayectorias de r_t
    T:     horizonte temporal
    """
    N, M_plus_1 = paths.shape
    M = M_plus_1 - 1
    dt = T / M

    # Sumamos r_t desde t_0 hasta t_{M-1} en cada trayectoria
    integral_r = dt * paths[:, :-1].sum(axis=1)

    # Factor de descuento
    D_T = np.exp(-integral_r)
    return D_T



def forward_price_mc(r0, kappa, theta, sigma, T, M, K, N, rng=None):
    """
    Consigna 7 (parte 1).
    Calcula el precio del forward para un tamaño de muestra N fijo:

        V0 ≈ (1/N) ∑_i D_T^{(i)} (r_T^{(i)} − K)

    Devuelve:
      - V0_hat: estimador Monte Carlo del precio
      - var_payoff: varianza muestral de los payoffs
      - payoff: array con los payoffs descontados
    """
    if rng is None:
        rng = np.random.default_rng()

    # Simulamos las trayectorias de r_t
    paths = simulate_vasicek_paths(r0, kappa, theta, sigma, T, M, N, rng)
    r_T = paths[:, -1]

    # Factor de descuento (Consigna 6)
    D_T = discount_factor_mc(paths, T)

    # Payoff descontado
    payoff = D_T * (r_T - K)

    # Estimador MC del precio
    V0_hat = payoff.mean()

    # Varianza muestral del payoff (Var[payoff])
    var_payoff = payoff.var(ddof=1)

    return V0_hat, var_payoff, payoff


def forward_convergence_experiment(r0, kappa, theta, sigma, T, M, K,
                                   Ns, N_ref, rng=None):
    """
    Consigna 7 (parte 2).
    Corre el pricing del forward para distintos tamaños de muestra N
    y calcula varianzas y errores relativos usando un valor de referencia
    con N_ref.

    Devuelve:
      - V_ref: precio de referencia con N_ref
      - results: lista de diccionarios, uno por cada N
    """
    if rng is None:
        rng = np.random.default_rng()

    # Precio de referencia con N_ref
    V_ref, var_payoff_ref, _ = forward_price_mc(
        r0, kappa, theta, sigma, T, M, K, N_ref, rng
    )

    results = []

    for N in Ns:
        V_hat, var_payoff, payoff = forward_price_mc(
            r0, kappa, theta, sigma, T, M, K, N, rng
        )

        var_estimator = var_payoff / N  # Var( V_hat )

        err_abs = abs(V_hat - V_ref)
        err_rel = err_abs / abs(V_ref) if V_ref != 0 else np.nan

        results.append(
            {
                "N": N,
                "V_hat": V_hat,
                "var_payoff": var_payoff,
                "var_estimator": var_estimator,
                "err_abs": err_abs,
                "err_rel": err_rel,
            }
        )

    return V_ref, results


r0    = 0.03
kappa = 0.5
theta = 0.04
sigma = 0.02
T     = 1.0

M = 500
K = 0.035

Ns    = [10**2, 5*10**2, 10**3, 5*10**3, 10**4, 5*10**4]
N_ref = 10**6

rng = np.random.default_rng(42)

V_ref, results = forward_convergence_experiment(
    r0, kappa, theta, sigma, T, M, K, Ns, N_ref, rng
)

print("=== CONSIGNA 7: FORWARD – CONVERGENCIA EN FUNCIÓN DE N ===\n")
print("Precio de referencia (N_ref =", N_ref, "): V_ref =", round(V_ref, 8), "\n")

print("N        V_hat        Var(est)      Err_rel")
print("-" * 52)
for res in results:
    print(
        "N:", res["N"],
        " V_hat:", round(res["V_hat"], 6),
        " Var(est):", round(res["var_estimator"], 6),
        " Err_rel:", round(res["err_rel"], 6)
    )


    r0    = 0.03
kappa = 0.5
theta = 0.04
sigma = 0.02
T     = 1.0

M = 500
K = 0.035

Ns    = [10**2, 5*10**2, 10**3, 5*10**3, 10**4, 5*10**4]
N_ref = 10**6

rng = np.random.default_rng(42)

V_ref, results = forward_convergence_experiment(
    r0, kappa, theta, sigma, T, M, K, Ns, N_ref, rng
)

print("=== CONSIGNA 8: ANÁLISIS FINAL DEL FORWARD ===\n")
print("Precio de referencia (N_ref =", N_ref, "): V_ref =", round(V_ref, 8), "\n")

print("N        V_hat        Var(est)      Err_rel")
print("-" * 52)
for res in results:
    var_est = res["var_estimator"]
    print(
        "N:", res["N"],
        " V_hat:", round(res["V_hat"], 6),
        " Var(est):", round(var_est, 6),
        " Err_rel:", round(res["err_rel"], 6)
    )

# -------- Gráfico error vs N --------
N_vals = [res["N"] for res in results]
errors = [res["err_rel"] for res in results]

plt.figure()
plt.loglog(N_vals, errors, marker="o")
plt.xlabel("N (número de trayectorias)")
plt.ylabel("Error relativo")
plt.title("Error relativo del precio del Forward vs N")
plt.grid(True, which="both")
plt.show()