"""
Generate feature attribution visualisations from TreeSHAP output.
Produces two figures used in the paper's Results section:

Figure A — Mean |φ| bar chart (global feature importance)
  Shows which features the model consistently relies on, averaged
  across 500 test samples.

Figure B — SHAP value distribution strip plot (beeswarm-style)
  Shows the *direction* and *spread* of each feature's attribution:
  positive φ pushes the prediction toward >50K income, negative φ
  toward ≤50K.  Colour encodes the feature value (red = high, blue = low).
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os

os.makedirs("figures", exist_ok=True)

# ──────────────────────────────────────────────
# Load
# ──────────────────────────────────────────────
shap_all   = np.load("data/treeshap_all.npy")    # (500, 10)
X_test     = np.load("data/X_test.npy")[:500]    # matching samples
feat_names = np.load("data/feature_names.npy", allow_pickle=True).tolist()

N, M = shap_all.shape

# ──────────────────────────────────────────────
# Figure A: Mean |φ| bar chart
# ──────────────────────────────────────────────
mean_abs = np.abs(shap_all).mean(axis=0)
order    = np.argsort(mean_abs)[::-1]    # descending

fig_a, ax_a = plt.subplots(figsize=(8, 5))

bars = ax_a.barh(
    [feat_names[i] for i in order[::-1]],
    mean_abs[order[::-1]],
    color="#2563eb",
    edgecolor="none",
    height=0.6,
)

ax_a.set_xlabel("Mean |SHAP value|  (average impact on prediction)", fontsize=11)
ax_a.set_title(
    "Global Feature Importance via TreeSHAP\n"
    f"Adult Income dataset — {N} test samples, RandomForest (50 trees)",
    fontsize=11,
)
ax_a.spines[["top", "right"]].set_visible(False)
ax_a.tick_params(axis="y", labelsize=10)

# Value labels
for bar, val in zip(bars, mean_abs[order[::-1]]):
    ax_a.text(val + 0.0005, bar.get_y() + bar.get_height() / 2,
              f"{val:.4f}", va="center", ha="left", fontsize=8.5, color="#374151")

plt.tight_layout()
fig_a.savefig("figures/feature_importance.png", dpi=150, bbox_inches="tight")
print("Saved: figures/feature_importance.png")

# ──────────────────────────────────────────────
# Figure B: SHAP distribution strip plot
# ──────────────────────────────────────────────
# Sort features by mean |φ| (most important at top)
sorted_features = [feat_names[i] for i in order]

# Normalise feature values to [0, 1] for colour mapping
X_norm = (X_test - X_test.min(axis=0)) / (X_test.max(axis=0) - X_test.min(axis=0) + 1e-9)

cmap = plt.cm.RdBu_r       # blue = low feature value, red = high
norm = mcolors.Normalize(vmin=0, vmax=1)

fig_b, ax_b = plt.subplots(figsize=(9, 6))

np.random.seed(42)
for row_idx, feat_name in enumerate(sorted_features):
    j     = feat_names.index(feat_name)   # column index
    phi_j = shap_all[:, j]
    fval_j = X_norm[:, j]

    # Add small vertical jitter to spread overlapping points
    jitter = np.random.uniform(-0.25, 0.25, size=N)
    colors = cmap(norm(fval_j))

    ax_b.scatter(phi_j, np.full(N, row_idx) + jitter,
                 c=colors, s=10, alpha=0.6, linewidths=0)

# Axes formatting
ax_b.set_yticks(range(M))
ax_b.set_yticklabels(sorted_features, fontsize=10)
ax_b.axvline(0, color="black", linewidth=0.8, linestyle="--")
ax_b.set_xlabel("SHAP value  φ  (impact on P(income > 50K))", fontsize=11)
ax_b.set_title(
    "Feature Attribution Distribution via TreeSHAP\n"
    f"Adult Income dataset — {N} test samples",
    fontsize=11,
)
ax_b.spines[["top", "right"]].set_visible(False)

# Colour bar
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig_b.colorbar(sm, ax=ax_b, pad=0.01, shrink=0.6)
cbar.set_label("Feature value\n(normalised: blue=low, red=high)", fontsize=9)
cbar.set_ticks([0, 0.5, 1])
cbar.set_ticklabels(["Low", "Mid", "High"])

plt.tight_layout()
fig_b.savefig("figures/shap_distribution.png", dpi=150, bbox_inches="tight")
print("Saved: figures/shap_distribution.png")

# ──────────────────────────────────────────────
# Quick summary printout
# ──────────────────────────────────────────────
print(f"\nTop 3 most influential features:")
for rank, i in enumerate(order[:3], 1):
    print(f"  {rank}. {feat_names[i]:20s}  mean|φ| = {mean_abs[i]:.5f}")
