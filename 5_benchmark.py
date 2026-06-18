"""
Wall-clock runtime comparison: brute-force O(n·2ⁿ) vs TreeSHAP O(T·L·D²)
as the number of features n grows from 3 to 10.

Methodology
-----------
For each n in {3,4,...,10}:
  1. Subset the first n columns of X_train / X_test.
  2. Train a fresh RandomForestClassifier (same hyper-params each time).
  3. Time brute-force Shapley on 1 sample (n<=8 only; beyond that is untractable).
  4. Time TreeSHAP on the same sample.
  5. Record both runtimes.

Brute-force results for n=9,10 are extrapolated from the O(n·2ⁿ) fit.
"""

import os, sys, time, types, importlib.util, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

# ── Portable import of sibling scripts ────────────────────────────────
HERE = pathlib.Path(__file__).resolve().parent

def _load(filename, module_name):
    path = HERE / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod  = types.ModuleType(module_name)
    spec.loader.exec_module(mod)
    return mod

bf_mod = _load("2_brute_force_shap.py", "bf")
ts_mod = _load("3_treeshap.py",         "ts")

brute_force_shapley = bf_mod.brute_force_shapley
TreeSHAPExplainer   = ts_mod.TreeSHAPExplainer

# ── Load data ──────────────────────────────────────────────────────────
X_train = np.load("data/X_train.npy")
X_test  = np.load("data/X_test.npy")
y_train = np.load("data/y_train.npy")
os.makedirs("figures", exist_ok=True)

RF_PARAMS = dict(
    n_estimators=50, max_depth=8,
    min_samples_leaf=5, random_state=42, n_jobs=-1
)
N_REPEAT       = 3
FEATURE_COUNTS = [3, 4, 5, 6, 7, 8, 9, 10]
BF_MAX_N       = 8    # brute-force only measured up to here

# ── Run benchmark ──────────────────────────────────────────────────────
bf_ns, bf_times = [], []
ts_times = []

print(f"{'n':>3}  {'BF time (s)':>14}  {'TS time (s)':>13}  {'Speedup':>10}")
print("─" * 48)

for n in FEATURE_COUNTS:
    Xtr = X_train[:, :n]
    Xte = X_test[:,  :n]
    x0  = Xte[0]

    rf  = RandomForestClassifier(**RF_PARAMS)
    rf.fit(Xtr, y_train)
    exp = TreeSHAPExplainer(rf)

    # TreeSHAP: measure for all n
    reps = []
    for _ in range(N_REPEAT):
        t0 = time.perf_counter()
        exp.explain(x0.reshape(1, -1))
        reps.append(time.perf_counter() - t0)
    t_ts = min(reps)
    ts_times.append(t_ts)

    # Brute-force: only for n <= BF_MAX_N
    if n <= BF_MAX_N:
        reps_bf = []
        n_reps = 1 if n >= 7 else N_REPEAT    # large n is slow
        for _ in range(n_reps):
            t0 = time.perf_counter()
            brute_force_shapley(rf, x0)
            reps_bf.append(time.perf_counter() - t0)
        t_bf = min(reps_bf)
        bf_ns.append(n)
        bf_times.append(t_bf)
        speedup = t_bf / t_ts
        print(f"{n:>3}  {t_bf:>14.4f}  {t_ts:>13.4f}  {speedup:>9.1f}×")
    else:
        print(f"{n:>3}  {'(extrapolated)':>14}  {t_ts:>13.4f}  {'—':>10}")

# ── Extrapolate BF for n=9,10 using fitted O(n·2^n) curve ─────────────
import numpy as np
from scipy.optimize import curve_fit   # fallback: use manual fit

def bf_model(n, C):
    return C * n * 2**n

# Fit C to measured BF data
x_fit = np.array(bf_ns, dtype=float)
y_fit = np.array(bf_times)
C_fit = float(np.dot(y_fit, x_fit * 2**x_fit) / np.dot(x_fit * 2**x_fit, x_fit * 2**x_fit))
bf_extrap_ns   = [n for n in FEATURE_COUNTS if n > BF_MAX_N]
bf_extrap_vals = [C_fit * n * 2**n for n in bf_extrap_ns]
print(f"\nBF extrapolation (O(n·2ⁿ), fit to n≤{BF_MAX_N}):")
for n, v in zip(bf_extrap_ns, bf_extrap_vals):
    idx = FEATURE_COUNTS.index(n)
    print(f"  n={n}: ~{v:.0f}s  (est. {v/ts_times[idx]:.0f}× slower than TreeSHAP)")

# ── Plot ───────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8.5, 5.2))

# Brute-force: measured (solid) + extrapolated (dashed)
ax.plot(bf_ns, bf_times, "o-", color="#dc2626", lw=2.2, markersize=7,
        label="Brute-force  O(n·2ⁿ)  [measured]")
ax.plot(
    [bf_ns[-1]] + bf_extrap_ns,
    [bf_times[-1]] + bf_extrap_vals,
    "--", color="#dc2626", lw=1.8, alpha=0.55,
    label="Brute-force  [extrapolated]"
)

# TreeSHAP: all n
ax.plot(FEATURE_COUNTS, ts_times, "s-", color="#2563eb", lw=2.2, markersize=7,
        label="TreeSHAP  O(T·L·D²)")

ax.set_yscale("log")
ax.set_xlabel("Number of features  n", fontsize=12)
ax.set_ylabel("Runtime per sample  (seconds, log scale)", fontsize=12)
ax.set_title(
    "Runtime Comparison: Brute-Force vs TreeSHAP\n"
    "Adult Income — 1 sample, RF 50 trees, max_depth=8  (N_REPEAT=3, take min)",
    fontsize=10.5
)
ax.set_xticks(FEATURE_COUNTS)
ax.legend(fontsize=10)
ax.grid(True, which="both", alpha=0.3)

# Annotate measured speedup at n=BF_MAX_N
sp = bf_times[-1] / ts_times[FEATURE_COUNTS.index(BF_MAX_N)]
ax.annotate(
    f"{sp:.0f}× faster\nat n={BF_MAX_N}",
    xy=(BF_MAX_N, ts_times[FEATURE_COUNTS.index(BF_MAX_N)]),
    xytext=(BF_MAX_N - 2.2, ts_times[FEATURE_COUNTS.index(BF_MAX_N)] * 6),
    arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.3),
    fontsize=10, color="#1d4ed8"
)

plt.tight_layout()
plt.savefig("figures/runtime_comparison.png", dpi=150, bbox_inches="tight")
print(f"\nFigure saved: figures/runtime_comparison.png")
