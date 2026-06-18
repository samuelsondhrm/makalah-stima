"""
Exact Shapley values via brute-force subset enumeration.
Uses the SMALL verification model (n_estimators=5, max_depth=4)
to keep runtime tractable: O(n * 2^n * T * D).

For n=10 features, 2^10=1024 subsets, T=5 trees, D=4:
~200 K tree-node visits per sample → feasible in seconds.
"""

import pickle, numpy as np
from itertools import combinations
from math import factorial


def _marginal_tree(tree_obj, x, present: frozenset) -> float:
    t = tree_obj.tree_

    def recurse(node):
        if t.children_left[node] == -1:
            v = t.value[node][0]
            return float(v[1]) / float(v.sum()) if v.sum() > 0 else 0.0
        feat    = t.feature[node]
        n_tot   = t.n_node_samples[node]
        n_left  = t.n_node_samples[t.children_left[node]]
        n_right = t.n_node_samples[t.children_right[node]]
        if feat in present:
            child = (t.children_left[node] if x[feat] <= t.threshold[node]
                     else t.children_right[node])
            return recurse(child)
        vl = recurse(t.children_left[node])
        vr = recurse(t.children_right[node])
        return (n_left * vl + n_right * vr) / n_tot

    return recurse(0)


def _marginal_forest(model, x, present: frozenset) -> float:
    return float(np.mean([_marginal_tree(e, x, present)
                          for e in model.estimators_]))


def brute_force_shapley(model, x: np.ndarray) -> np.ndarray:
    M     = x.shape[0]
    phi   = np.zeros(M)
    M_fac = factorial(M)
    others_all = list(range(M))

    for k in range(M):
        others = [j for j in others_all if j != k]
        phi_k  = 0.0
        for size in range(M):
            w = factorial(size) * factorial(M - size - 1) / M_fac
            for S in combinations(others, size):
                S_f  = frozenset(S)
                v_in  = _marginal_forest(model, x, S_f | {k})
                v_out = _marginal_forest(model, x, S_f)
                phi_k += w * (v_in - v_out)
        phi[k] = phi_k
    return phi


if __name__ == "__main__":
    import time
    with open("data/model_small.pkl", "rb") as f:
        model = pickle.load(f)
    X_test      = np.load("data/X_test.npy")
    feat_names  = np.load("data/feature_names.npy", allow_pickle=True)

    N_SAMPLES = 5
    M = X_test.shape[1]
    print(f"Brute-force Shapley | n={M} | 2^n={2**M} | "
          f"trees={len(model.estimators_)} | samples={N_SAMPLES}\n")

    bf = np.zeros((N_SAMPLES, M))
    for i in range(N_SAMPLES):
        t0 = time.perf_counter()
        bf[i] = brute_force_shapley(model, X_test[i])
        elapsed = time.perf_counter() - t0
        top = feat_names[np.argmax(np.abs(bf[i]))]
        print(f"  Sample {i+1}/{N_SAMPLES}  sum(φ)={bf[i].sum():+.4f}  "
              f"top={top:<20}  ({elapsed:.1f}s)")

    np.save("data/bf_shap_values.npy", bf)
    print(f"\nSaved data/bf_shap_values.npy  shape={bf.shape}")
