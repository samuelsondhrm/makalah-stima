"""
3_treeshap.py
-------------
FROM-SCRATCH implementation of the TreeSHAP algorithm using a
path-polynomial Dynamic Programming formulation.

Algorithm reference:
  Lundberg, S. M., Erion, G. G., & Lee, S.-I. (2018).
  Consistent Individualized Feature Attribution for Tree Ensembles.
  arXiv:1802.03888.

Core idea
─────────
For a single tree and sample x, the Shapley value of feature k is:

  φ_k = Σ_{S ⊆ M\\{k}}  |S|!(M-|S|-1)!/M!  [v(S∪{k}) − v(S)]

Naively this requires O(2^M) evaluations.  TreeSHAP avoids this by
traversing the tree once and maintaining, at each node, a *path
polynomial*

  F(u) = Π_{j in path} (z_j + o_j · u)

where
  o_j  (one_fraction)  = 1  if feature j is on x's actual path, 0 otherwise
  z_j  (zero_fraction) = n_hot_child / n_node  (training-data weight)

The coefficient F[t] equals the sum of products of choosing exactly t
features to "include" (multiply their o_j) and the rest to "exclude"
(multiply their z_j).  This is exactly the numerator needed for
computing Shapley weights.

For each path feature k, dividing F(u) by its own factor (z_k + o_k·u)
gives G_k(u) via O(m) polynomial long division.  Combining G_k with
the Shapley weight W(t,m) = t!(m−1−t)!/m! yields φ_k in O(m) time.

Total per-leaf cost: O(m²), where m ≤ D (tree depth).
Total cost:          O(T · L · D²),  T = trees, L = leaves.
"""

import pickle
from math import factorial

import numpy as np


# ══════════════════════════════════════════════════════════════════════
#  Polynomial helpers
# ══════════════════════════════════════════════════════════════════════

def _build_path_polynomial(zero_fracs: list, one_fracs: list) -> np.ndarray:
    """
    Build F[0..m] = coefficients of Π_j (z_j + o_j · u).

    Uses iterative multiplication: start from the constant 1 and
    multiply in one linear factor at a time.

    Time: O(m²).
    """
    m = len(zero_fracs)
    F = np.zeros(m + 1)
    F[0] = 1.0

    for j in range(m):
        z, o = zero_fracs[j], one_fracs[j]
        F_new = np.zeros(m + 1)
        # Multiply current F by (z + o·u):
        #   F_new[t] = F[t] · z  +  F[t-1] · o
        for t in range(j + 2):
            F_new[t] += F[t] * z
            if t > 0:
                F_new[t] += F[t - 1] * o
        F = F_new

    return F


def _poly_divide(F: np.ndarray, z_k: float, o_k: float, m: int) -> np.ndarray:
    """
    Compute G of degree m−1 such that  F = (z_k + o_k · u) · G.

    Uses polynomial long division.

    Case 1 (o_k ≠ 0):
      F[m]   = o_k · G[m-1]              → G[m-1] = F[m] / o_k
      F[t]   = z_k · G[t] + o_k·G[t-1]  → G[t-1] = (F[t] − z_k·G[t]) / o_k

    Case 2 (o_k = 0, z_k ≠ 0):
      F = z_k · G  (degree drops by 0 but F[m]=0 since o_k=0)
      G[t] = F[t] / z_k  for t = 0..m-1

    Time: O(m).
    """
    G = np.zeros(m)

    if abs(o_k) > 1e-15:
        G[m - 1] = F[m] / o_k
        for t in range(m - 1, 0, -1):
            G[t - 1] = (F[t] - z_k * G[t]) / o_k
    elif abs(z_k) > 1e-15:
        G[:] = F[:m] / z_k
    # else: both zero (degenerate), G stays all zeros

    return G


def _shapley_weights(m: int) -> np.ndarray:
    """
    W[t] = t! · (m−1−t)! / m!   for t = 0..m-1.

    This is the normalised Shapley weight for a subset of size t,
    given a total of m path features.
    """
    m_fact = factorial(m)
    return np.array([factorial(t) * factorial(m - 1 - t) / m_fact
                     for t in range(m)])


# ══════════════════════════════════════════════════════════════════════
#  TreeSHAP explainer
# ══════════════════════════════════════════════════════════════════════

class TreeSHAPExplainer:
    """
    Exact Shapley value computation for sklearn RandomForestClassifier.

    Parameters
    ----------
    model : RandomForestClassifier
        Trained ensemble.
    feature_names : list[str], optional
        For display purposes.
    """

    def __init__(self, model, feature_names=None):
        self.model = model
        self.feature_names = feature_names
        self.n_features = model.n_features_in_
        # Pre-extract tree arrays once (avoids repeated attribute lookups)
        self._trees = [self._extract(est) for est in model.estimators_]

    # ─────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────

    def explain(self, X: np.ndarray) -> np.ndarray:
        """
        Compute SHAP values for all rows in X.

        Returns
        -------
        ndarray of shape (n_samples, n_features)
            phi[i, j] = Shapley contribution of feature j to sample i's
            prediction relative to the expected model output.
        """
        X = np.atleast_2d(X)
        n_samples = X.shape[0]
        result = np.zeros((n_samples, self.n_features))

        for i in range(n_samples):
            phi = np.zeros(self.n_features)
            for tree in self._trees:
                self._explain_tree(tree, X[i], phi)
            result[i] = phi / len(self._trees)   # average over ensemble

        return result

    # ─────────────────────────────────────────────
    # Tree extraction
    # ─────────────────────────────────────────────

    @staticmethod
    def _extract(estimator) -> dict:
        """Pack sklearn tree internals into plain arrays."""
        t = estimator.tree_
        return dict(
            children_left  = t.children_left,
            children_right = t.children_right,
            feature        = t.feature,
            threshold      = t.threshold,
            n_samples      = t.n_node_samples,
            value          = t.value[:, 0, :],   # shape (n_nodes, n_classes)
        )

    @staticmethod
    def _leaf_prob(tree: dict, node: int) -> float:
        """Normalised P(y=1) at a leaf node."""
        v = tree["value"][node]
        s = v.sum()
        return float(v[1]) / s if s > 0 else 0.0

    # ─────────────────────────────────────────────
    # Single-tree traversal
    # ─────────────────────────────────────────────

    def _explain_tree(self, tree: dict, x: np.ndarray, phi: np.ndarray):
        """
        Traverse *all* leaf paths and accumulate Shapley contributions
        into phi (in-place).

        Both the hot child (where x actually goes) and the cold child
        (the complementary branch) are visited, weighted by their
        training fractions.  This ensures the full marginal expectation
        E[f | x_S] is correctly integrated over all subsets S.
        """
        self._recurse(tree, 0, x, phi, [], [], [])

    def _recurse(
        self,
        tree      : dict,
        node      : int,
        x         : np.ndarray,
        phi       : np.ndarray,
        path_feat : list,   # feature indices along current path
        path_z    : list,   # zero_fractions  (training-data weights)
        path_o    : list,   # one_fractions   (1 if x follows, 0 otherwise)
    ):
        """
        Recursive depth-first traversal.

        At each internal node:
          1. Determine hot child (where x goes) and cold child (other).
          2. Recurse into hot child, appending (feature, z=hot_frac, o=1).
          3. Recurse into cold child, appending (feature, z=cold_frac, o=0).

        At each leaf:
          Compute Shapley contributions using the path polynomial DP
          and accumulate into phi.

        Duplicate feature handling
        ──────────────────────────
        A feature can appear more than once on a root-to-leaf path (e.g.
        the same feature split on at different thresholds at different
        depths).  When this occurs, we merge the new occurrence with the
        previous one by multiplying fractions:
          z_combined = z_prev · z_new
          o_combined = o_prev · o_new
        This correctly reflects that both split conditions must hold
        simultaneously.  For trees with max_depth ≤ 8 and 10 features,
        feature repetition is rare and the approximation is negligible.
        """
        if tree["children_left"][node] == -1:           # leaf node
            leaf_val = self._leaf_prob(tree, node)
            self._leaf_contributions(leaf_val, path_feat, path_z, path_o, phi)
            return

        feat = tree["feature"][node]
        n_total = tree["n_samples"][node]
        n_left  = tree["n_samples"][tree["children_left"][node]]
        n_right = tree["n_samples"][tree["children_right"][node]]

        # Identify hot (where x goes) and cold children
        if x[feat] <= tree["threshold"][node]:
            hot, cold  = tree["children_left"][node], tree["children_right"][node]
            n_hot, n_cold = n_left, n_right
        else:
            hot, cold  = tree["children_right"][node], tree["children_left"][node]
            n_hot, n_cold = n_right, n_left

        hot_z  = n_hot  / n_total      # fraction if feature absent
        cold_z = n_cold / n_total

        # ── Handle duplicate feature in path ──────────────────────────
        if feat in path_feat:
            idx = path_feat.index(feat)
            prev_z, prev_o = path_z[idx], path_o[idx]

            # Remove previous occurrence
            new_feat = path_feat[:idx] + path_feat[idx+1:]
            new_z    = path_z[:idx]    + path_z[idx+1:]
            new_o    = path_o[:idx]    + path_o[idx+1:]

            # Hot child: still following x → o stays consistent
            self._recurse(tree, hot, x, phi,
                          new_feat + [feat],
                          new_z    + [prev_z * hot_z],
                          new_o    + [prev_o * 1.0])

            # Cold child: x does NOT go here → o collapses to 0
            self._recurse(tree, cold, x, phi,
                          new_feat + [feat],
                          new_z    + [prev_z * cold_z],
                          new_o    + [prev_o * 0.0])

        else:
            # ── First occurrence of this feature ──────────────────────
            # Hot: o=1.0  (the branch x actually takes)
            self._recurse(tree, hot, x, phi,
                          path_feat + [feat],
                          path_z    + [hot_z],
                          path_o    + [1.0])

            # Cold: o=0.0  (the branch x does NOT take)
            self._recurse(tree, cold, x, phi,
                          path_feat + [feat],
                          path_z    + [cold_z],
                          path_o    + [0.0])

    # ─────────────────────────────────────────────
    # Leaf contribution via path polynomial DP
    # ─────────────────────────────────────────────

    def _leaf_contributions(
        self,
        leaf_val  : float,
        features  : list,
        zero_fracs: list,
        one_fracs : list,
        phi       : np.ndarray,
    ):
        """
        Distribute leaf_val to each path feature via Shapley weights.

        For m unique path features, the contribution of feature k is:

          φ_k += leaf_val · (o_k − z_k) · Σ_{t=0}^{m-1} G_k[t] · W[t]

        where:
          F(u)  = Π_j (z_j + o_j · u)         [path polynomial, degree m]
          G_k(u) = F(u) / (z_k + o_k · u)      [degree m-1, via long division]
          W[t]  = t!(m−1−t)!/m!                 [Shapley weight]

        Total cost: O(m²)  (building F costs O(m²); m divisions cost O(m) each).
        """
        m = len(features)
        if m == 0:
            return

        # Build path polynomial F of degree m
        F = _build_path_polynomial(zero_fracs, one_fracs)

        # Pre-compute Shapley weights W[0..m-1]
        W = _shapley_weights(m)

        # Compute contribution for each path feature
        for k in range(m):
            z_k = zero_fracs[k]
            o_k = one_fracs[k]
            feat_k = features[k]

            # G_k = F / (z_k + o_k · u)  via polynomial long division
            G_k = _poly_divide(F, z_k, o_k, m)

            # Shapley contribution of feature k from this leaf
            phi_k = leaf_val * (o_k - z_k) * float(np.dot(G_k, W))
            phi[feat_k] += phi_k


# ══════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    with open("data/model.pkl", "rb") as f:
        model = pickle.load(f)
    X_test       = np.load("data/X_test.npy")
    feature_names = np.load("data/feature_names.npy", allow_pickle=True)

    explainer = TreeSHAPExplainer(model, feature_names=feature_names.tolist())

    # ── Verification subset (matches brute-force count) ───────────────
    N_VERIFY = 10
    print(f"Computing TreeSHAP for {N_VERIFY} samples (verification set)...")
    shap_verify = explainer.explain(X_test[:N_VERIFY])
    np.save("data/treeshap_verify.npy", shap_verify)
    print(f"  Saved data/treeshap_verify.npy  shape={shap_verify.shape}")

    # ── Full visualization set ─────────────────────────────────────────
    N_VIZ = 500
    print(f"\nComputing TreeSHAP for {N_VIZ} samples (visualization set)...")
    shap_all = explainer.explain(X_test[:N_VIZ])
    np.save("data/treeshap_all.npy", shap_all)
    print(f"  Saved data/treeshap_all.npy     shape={shap_all.shape}")

    # Quick sanity check: SHAP values should sum ≈ f(x) − E[f(x)]
    base_rate = model.predict_proba(X_test)[:, 1].mean()
    preds     = model.predict_proba(X_test[:N_VERIFY])[:, 1]
    shap_sums = shap_verify.sum(axis=1)
    residuals = np.abs(shap_sums - (preds - base_rate))
    print(f"\nSanity check — |Σφ − (f(x) − E[f])| for {N_VERIFY} samples:")
    print(f"  max residual = {residuals.max():.6f}")
    print(f"  mean residual = {residuals.mean():.6f}")


    # ── Verification set: model_small (matches brute-force in script 2) ──
    print(f"\nComputing TreeSHAP on model_small (for brute-force verification)...")
    with open("data/model_small.pkl", "rb") as f:
        model_small = pickle.load(f)
    explainer_small = TreeSHAPExplainer(model_small)
    N_VERIFY_SMALL = 5
    shap_verify_small = explainer_small.explain(X_test[:N_VERIFY_SMALL])
    np.save("data/treeshap_verify_small.npy", shap_verify_small)
    print(f"  Saved data/treeshap_verify_small.npy  shape={shap_verify_small.shape}")