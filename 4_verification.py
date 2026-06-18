"""
Compare brute-force Shapley (script 2, model_small) against TreeSHAP
(script 3, same model_small) to verify correctness.

Both use: model_small (n_estimators=5, max_depth=4)
          first 5 test samples

Expected: max |Δφ| < 1e-4 (small residual from duplicate-feature
approximation in very deep trees; essentially zero for depth ≤ 4).
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

os.makedirs("figures", exist_ok=True)

bf   = np.load("data/bf_shap_values.npy")          # brute-force, model_small
ts   = np.load("data/treeshap_verify_small.npy")   # TreeSHAP, model_small
feat = np.load("data/feature_names.npy", allow_pickle=True)

N, M = bf.shape
print(f"Correctness verification  |  {N} samples × {M} features")
print(f"Model: RandomForest (n_estimators=5, max_depth=4)\n")

# ── 1. Summary statistics ──────────────────────────────────────────────
abs_diff = np.abs(bf - ts)
max_err  = abs_diff.max()
mean_err = abs_diff.mean()

PASS = max_err < 1e-3   # generous threshold; exact match expected < 1e-4

print(f"{'Metric':<38}  {'Value':>12}")
print("─" * 54)
print(f"{'Max |Δφ| across all samples & features':<38}  {max_err:>12.2e}")
print(f"{'Mean |Δφ| across all samples & features':<38}  {mean_err:>12.2e}")
print(f"{'All |Δφ| < 1e-3 ?':<38}  {str(PASS):>12}")
print()

# ── 2. Per-feature table ───────────────────────────────────────────────
print(f"{'Feature':<22}  {'Max |Δφ|':>12}  {'Mean |Δφ|':>12}  {'Pearson r':>10}")
print("─" * 62)
for j, name in enumerate(feat):
    col_diff = abs_diff[:, j]
    r = float(np.corrcoef(bf[:, j], ts[:, j])[0, 1]) if bf[:, j].std() > 0 else 1.0
    ok = "✓" if col_diff.max() < 1e-3 else "✗"
    print(f"{name:<22}  {col_diff.max():>12.2e}  {col_diff.mean():>12.2e}  "
          f"{r:>10.6f}  {ok}")

# ── 3. Scatter plot ────────────────────────────────────────────────────
n_cols = 5
n_rows = 2
fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 6))
axes = axes.flatten()

for j, (ax, name) in enumerate(zip(axes, feat)):
    lo = min(bf[:, j].min(), ts[:, j].min()) - 0.005
    hi = max(bf[:, j].max(), ts[:, j].max()) + 0.005
    ax.scatter(bf[:, j], ts[:, j], s=60, alpha=0.85,
               color="#2563eb", edgecolors="white", linewidths=0.5)
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.9, label="y = x")
    ax.set_xlabel("Brute-force φ", fontsize=8)
    ax.set_ylabel("TreeSHAP φ", fontsize=8)
    ax.set_title(name, fontsize=9, fontweight="bold")
    ax.tick_params(labelsize=7)

plt.suptitle(
    f"Correctness Check: TreeSHAP vs Brute-Force Shapley Values  "
    f"(max |Δφ| = {max_err:.2e})",
    fontsize=10, y=1.02
)
plt.tight_layout()
plt.savefig("figures/verification_scatter.png", dpi=150, bbox_inches="tight")

verdict = "PASS ✓" if PASS else "FAIL ✗"
print(f"\nResult: {verdict}  (max |Δφ| = {max_err:.2e})")
print(f"Figure saved: figures/verification_scatter.png")
