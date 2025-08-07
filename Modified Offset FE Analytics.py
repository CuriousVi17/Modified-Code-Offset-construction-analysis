import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom

def binomial_cdf_sum(n, t, p):
    """Returns the cumulative sum of binomial distribution up to t"""
    return binom.cdf(t, n, p)

def P_success_given_H(n, t, d_avg):
    """P[Success|H] using binomial CDF with average hamming distance d_avg"""
    return binomial_cdf_sum(n, t, d_avg)

def P_H1(n, t, p_bit):
    """Probability that d <= t"""
    return binomial_cdf_sum(n, t, p_bit)

def P_success_same(n, t, p_bit, d_same, lam, t_lam, d_same_lam):
    P_H1_val = P_H1(n, t, p_bit)
    P_H2_val = 1 - P_H1_val
    P_S_H1 = P_success_given_H(n, t, d_same)
    P_S_H2 = P_success_given_H(lam, t_lam, d_same_lam)
    return P_S_H1 * P_H1_val + P_S_H2 * P_H2_val

def P_success_diff(n, t, p_bit, d_diff, lam, t_lam, d_diff_lam):
    P_H1_val = P_H1(n, t, p_bit)
    P_H2_val = 1 - P_H1_val
    P_S_H1 = P_success_given_H(n, t, d_diff)
    P_S_H2 = P_success_given_H(lam, t_lam, d_diff_lam)
    return P_S_H1 * P_H1_val + P_S_H2 * P_H2_val

n = 512
lam = 64
p_bit_same = 0.15
p_bit_diff = 0.5
d_same = 0.1
d_same_lam = 0.1
d_diff = 0.5
d_diff_lam = 0.5

t_vals = np.linspace(0, 64, 100)
t_lam_vals = np.linspace(0, 32, 100)
T, T_lam = np.meshgrid(t_vals, t_lam_vals)

P_succ_same_grid = np.zeros_like(T)
FRR_grid = np.zeros_like(T)
FAR_grid = np.zeros_like(T)

for i in range(T.shape[0]):
    for j in range(T.shape[1]):
        t = int(round(T[i, j]))
        t_lam = int(round(T_lam[i, j]))
        P_succ_same = P_success_same(n, t, p_bit_same, d_same, lam, t_lam, d_same_lam)
        P_succ_diff = P_success_diff(n, t, p_bit_diff, d_diff, lam, t_lam, d_diff_lam)
        FRR = 1 - P_succ_same
        FAR = P_succ_diff

        P_succ_same_grid[i, j] = P_succ_same
        FRR_grid[i, j] = FRR
        FAR_grid[i, j] = FAR

def plot_heatmap(data, title, label):
    plt.figure(figsize=(10, 6))
    plt.contourf(T, T_lam, data, levels=100, cmap='viridis')
    plt.colorbar(label=label)
    plt.xlabel("t")
    plt.ylabel("t_lambda")
    plt.title(title)
    plt.grid(True)
    plt.show()

plot_heatmap(P_succ_same_grid, "P[Success|Same] Heatmap", "P[Success|Same]")
plot_heatmap(FRR_grid, "False Rejection Rate (FRR) Heatmap", "FRR")
plot_heatmap(FAR_grid, "False Acceptance Rate (FAR) Heatmap", "FAR")
