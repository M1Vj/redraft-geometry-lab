"""Extended pure-NumPy/stdlib unit tests for Phase 2 geometry, statistics, ablation, and contracts.

Zero torch/transformers/matplotlib/datasets imports so minimum-runtime CI remains offline and fast.
"""
import ast
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
import numpy as np

from redraft_geometry_lab import (
    PHASE2_ARMS,
    ValidationError,
    build_phase2_prompt,
    centered_linear_cka,
    copied_ngrams,
    cross_fitted_procrustes_residual,
    deterministic_fact_audit,
    distractor_intrusion_rate,
    fit_corpus_spherical_gaussian,
    gwet_ac1,
    holm_bonferroni,
    joint_qualified_yield,
    kendall_tau_order,
    krippendorff_alpha_interval,
    matched_null_zscores,
    mst_h0_total_length,
    ngram_overlap_rate,
    paired_family_bootstrap_pvalue,
    per_class_fnr_at_fpr,
    progression_ratio,
    recurrence_rate,
    word_sequence_similarity,
    writer_payload_phase2,
)
from redraft_geometry_lab.ablation import SLOTS


class Phase2GeometryExtendedTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261204)
        self.X = rng.normal(size=(10, 12))
        self.X /= np.linalg.norm(self.X, axis=1, keepdims=True)
        self.Y = rng.normal(size=(10, 20))
        self.Y /= np.linalg.norm(self.Y, axis=1, keepdims=True)

    # --- centered_linear_cka ---
    def test_cka_joint_row_permutation_invariance(self):
        perm = np.array([7, 2, 9, 0, 5, 1, 8, 3, 6, 4])
        base = centered_linear_cka(self.X, self.Y)
        permuted = centered_linear_cka(self.X[perm], self.Y[perm])
        self.assertAlmostEqual(base, permuted, places=10)

    def test_cka_isometric_embedding_across_dimensions_equals_one(self):
        rng = np.random.default_rng(31)
        q, _ = np.linalg.qr(rng.normal(size=(24, 12)))
        embedded = self.X @ q.T  # shape (10, 24), preserves inner products exactly
        self.assertAlmostEqual(centered_linear_cka(self.X, embedded), 1.0, places=10)

    def test_cka_extreme_finite_magnitudes_no_overflow(self):
        huge = self.X * 1e200
        tiny = self.X * 1e-200
        self.assertAlmostEqual(centered_linear_cka(huge, tiny), 1.0, places=10)

    def test_cka_one_sided_constant_returns_none(self):
        const = np.tile(np.array([[1.0, 0.0, 0.0]]), (10, 1))
        self.assertIsNone(centered_linear_cka(const, self.X))
        self.assertIsNone(centered_linear_cka(self.X, const))

    def test_cka_validation_rejections(self):
        with self.assertRaises(ValidationError):
            centered_linear_cka(self.X[:5], self.Y)
        with self.assertRaises(ValidationError):
            centered_linear_cka(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
        with self.assertRaises(ValidationError):
            centered_linear_cka(np.array([[1.0, 0.0]]), np.array([[1.0, 0.0]]))
        with self.assertRaises(ValidationError):
            centered_linear_cka(np.array([[1.0], [2.0]]), np.array([[1.0], [2.0]]))
        bad_zero = self.X.copy()
        bad_zero[3] = 0.0
        with self.assertRaises(ValidationError):
            centered_linear_cka(bad_zero, self.Y)
        bad_nan = self.X.copy()
        bad_nan[0, 0] = np.nan
        with self.assertRaises(ValidationError):
            centered_linear_cka(bad_nan, self.Y)
        bad_inf = self.X.copy()
        bad_inf[1, 1] = np.inf
        with self.assertRaises(ValidationError):
            centered_linear_cka(bad_inf, self.Y)

    # --- mst_h0_total_length ---
    def test_mst_h0_identical_rows_is_zero(self):
        dup = np.tile(np.array([[3.0, 4.0, 0.0]]), (6, 1))
        self.assertAlmostEqual(mst_h0_total_length(dup, metric="cosine"), 0.0, places=12)
        self.assertAlmostEqual(mst_h0_total_length(dup, metric="euclidean"), 0.0, places=12)

    def test_mst_h0_equilateral_triangle_and_metric_ordering(self):
        angles = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0])
        tri = np.column_stack([np.cos(angles), np.sin(angles)])
        # Pairwise cosine distance = 1 - (-0.5) = 1.5 -> 2 edges => 3.0
        # Pairwise euclidean distance = sqrt(3) -> 2 edges => 2*sqrt(3)
        self.assertAlmostEqual(mst_h0_total_length(tri, metric="cosine"), 3.0, places=10)
        self.assertAlmostEqual(mst_h0_total_length(tri, metric="euclidean"), 2.0 * np.sqrt(3.0), places=10)
        # On unit sphere, d_E = sqrt(2*d_C) >= d_C for all d_C in [0, 2]
        self.assertGreaterEqual(
            mst_h0_total_length(self.X, metric="euclidean"),
            mst_h0_total_length(self.X, metric="cosine"),
        )

    def test_mst_h0_rowwise_positive_scaling_invariance(self):
        scales = np.linspace(0.25, 17.5, len(self.X))[:, None]
        self.assertAlmostEqual(
            mst_h0_total_length(self.X, metric="cosine"),
            mst_h0_total_length(self.X * scales, metric="cosine"),
            places=10,
        )

    def test_mst_h0_rejects_bad_metric_and_invalid_matrix(self):
        with self.assertRaises(ValueError):
            mst_h0_total_length(self.X, metric="manhattan")
        with self.assertRaises(ValidationError):
            mst_h0_total_length(np.array([[1.0, 0.0]]))
        bad = self.X.copy()
        bad[0] = 0.0
        with self.assertRaises(ValidationError):
            mst_h0_total_length(bad)

    # --- progression_ratio ---
    def test_progression_ratio_two_distinct_points_is_one(self):
        pair = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.assertAlmostEqual(progression_ratio(pair), 1.0, places=12)

    def test_progression_ratio_all_identical_points_is_zero(self):
        same = np.tile(np.array([[0.0, 2.0, 0.0]]), (5, 1))
        self.assertAlmostEqual(progression_ratio(same), 0.0, places=12)

    def test_progression_ratio_reversal_and_rotation_invariance(self):
        q, _ = np.linalg.qr(np.random.default_rng(77).normal(size=(12, 12)))
        base = progression_ratio(self.X)
        self.assertAlmostEqual(base, progression_ratio(self.X[::-1]), places=10)
        self.assertAlmostEqual(base, progression_ratio(self.X @ q), places=10)

    def test_progression_ratio_hand_calculated_zigzag(self):
        zigzag = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
        # Net = sqrt(2), path = 3 * sqrt(2) -> exact 1/3
        self.assertAlmostEqual(progression_ratio(zigzag), 1.0 / 3.0, places=10)

    # --- recurrence_rate ---
    def test_recurrence_rate_threshold_monotonicity_and_bounds(self):
        r0 = recurrence_rate(self.X, threshold=-0.01)
        r1 = recurrence_rate(self.X, threshold=0.25)
        r2 = recurrence_rate(self.X, threshold=0.75)
        r3 = recurrence_rate(self.X, threshold=2.0)
        self.assertAlmostEqual(r0, 0.0, places=12)
        self.assertAlmostEqual(r3, 1.0, places=12)
        self.assertLessEqual(r1, r2)

    def test_recurrence_rate_rotation_invariant_and_order_sensitive(self):
        q, _ = np.linalg.qr(np.random.default_rng(19).normal(size=(12, 12)))
        self.assertAlmostEqual(
            recurrence_rate(self.X, threshold=0.9),
            recurrence_rate(self.X @ q, threshold=0.9),
            places=10,
        )
        # Adjacent copy vs separated copy
        adj = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
        sep = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 0.0]])
        self.assertAlmostEqual(recurrence_rate(adj, threshold=0.05), 0.0, places=12)
        self.assertAlmostEqual(recurrence_rate(sep, threshold=0.05), 1.0 / 3.0, places=12)

    def test_recurrence_rate_n_three_boundary(self):
        tri_return = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        self.assertAlmostEqual(recurrence_rate(tri_return, threshold=0.01), 1.0, places=12)
        tri_ortho = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        self.assertAlmostEqual(recurrence_rate(tri_ortho, threshold=0.5), 0.0, places=12)

    # --- fit_corpus_spherical_gaussian ---
    def test_fit_corpus_spherical_gaussian_enforces_shrinkage_floor_when_n_le_d(self):
        rng = np.random.default_rng(5)
        small_n = rng.normal(size=(8, 16))
        model = fit_corpus_spherical_gaussian(small_n, shrinkage=0.01)
        self.assertAlmostEqual(model["shrinkage"], 0.10, places=12)
        self.assertGreater(model["iso_std"], 0.0)

    def test_fit_corpus_spherical_gaussian_shrinkage_extremes(self):
        rng = np.random.default_rng(8)
        corpus = rng.normal(size=(60, 8))
        pure_iso = fit_corpus_spherical_gaussian(corpus, shrinkage=1.0)
        self.assertTrue(np.allclose(pure_iso["std_eigs"], 0.0))
        self.assertGreater(pure_iso["iso_std"], 0.0)

        no_shrink = fit_corpus_spherical_gaussian(corpus, shrinkage=0.0)
        self.assertAlmostEqual(no_shrink["iso_std"], 0.0, places=12)
        self.assertTrue(np.any(no_shrink["std_eigs"] > 0.0))

    def test_fit_corpus_spherical_gaussian_rejections(self):
        with self.assertRaises(ValidationError):
            fit_corpus_spherical_gaussian(self.X, shrinkage=-0.1)
        with self.assertRaises(ValidationError):
            fit_corpus_spherical_gaussian(self.X, shrinkage=1.2)
        bad = self.X.copy()
        bad[0] = 0.0
        with self.assertRaises(ValidationError):
            fit_corpus_spherical_gaussian(bad)

    # --- matched_null_zscores ---
    def test_matched_null_zscores_seed_determinism_and_variation(self):
        model = fit_corpus_spherical_gaussian(np.random.default_rng(42).normal(size=(80, 12)), shrinkage=0.05)
        r1 = matched_null_zscores(self.X, corpus_null_model=model, n_draws=25, seed=101)
        r2 = matched_null_zscores(self.X, corpus_null_model=model, n_draws=25, seed=101)
        r3 = matched_null_zscores(self.X, corpus_null_model=model, n_draws=25, seed=202)
        self.assertEqual(r1, r2)
        self.assertNotEqual(r1["cloud"]["mst_h0_cosine_length"]["null_mean"], r3["cloud"]["mst_h0_cosine_length"]["null_mean"])

    def test_matched_null_zscores_cloud_raw_invariant_under_permutation(self):
        perm = np.array([4, 9, 1, 7, 0, 8, 2, 6, 3, 5])
        r_orig = matched_null_zscores(self.X, corpus_null_model=None, n_draws=20, seed=7)
        r_perm = matched_null_zscores(self.X[perm], corpus_null_model=None, n_draws=20, seed=7)
        for metric in ("pairwise_cosine_mean", "centered_effective_rank", "centered_stable_rank", "mst_h0_cosine_length"):
            self.assertAlmostEqual(r_orig["cloud"][metric]["raw"], r_perm["cloud"][metric]["raw"], places=10)

    def test_matched_null_zscores_cached_vs_uncached_parity_and_cache_reuse(self):
        rng = np.random.default_rng(20261205)
        corpus = rng.normal(size=(160, 12))
        corpus /= np.linalg.norm(corpus, axis=1, keepdims=True)
        model = fit_corpus_spherical_gaussian(corpus, shrinkage=0.05)

        uncached = matched_null_zscores(self.X, corpus_null_model=model, n_draws=250, seed=101, cloud_null_cache=None)

        # Pre-populating cloud_null_cache with the uncached null moments must yield exact parity
        exact_cache = {
            len(self.X): {
                k: (v["null_mean"], v["null_std"]) for k, v in uncached["cloud"].items()
            }
        }
        cached_exact = matched_null_zscores(
            self.X, corpus_null_model=model, n_draws=250, seed=101, cloud_null_cache=exact_cache
        )
        self.assertEqual(uncached, cached_exact)

        # Fresh empty cache populates keyed by n, matches uncached B2 bitwise and B1 raw/moments closely,
        # and reuses cached moments identically across different documents of the same length n.
        fresh_cache = {}
        cached_a = matched_null_zscores(self.X, corpus_null_model=model, n_draws=250, seed=101, cloud_null_cache=fresh_cache)
        self.assertIn(len(self.X), fresh_cache)
        self.assertEqual(uncached["trajectory"], cached_a["trajectory"])
        for metric in ("pairwise_cosine_mean", "centered_effective_rank", "centered_stable_rank", "mst_h0_cosine_length"):
            self.assertAlmostEqual(uncached["cloud"][metric]["raw"], cached_a["cloud"][metric]["raw"], places=12)
            # Independent 250-draw Monte Carlo means from identical spherical Gaussian match within tight SE
            se_bound = 5.0 * max(uncached["cloud"][metric]["null_std"], cached_a["cloud"][metric]["null_std"]) / np.sqrt(250.0)
            self.assertLessEqual(
                abs(uncached["cloud"][metric]["null_mean"] - cached_a["cloud"][metric]["null_mean"]),
                se_bound,
                msg=f"Cached vs uncached null_mean diverged for {metric}",
            )

        # Second document of identical length reuses cached (null_mean, null_std) verbatim;
        # a shorter document populates an independent key without disturbing len(self.X).
        other_same_n = corpus[20 : 20 + len(self.X)]
        cached_b = matched_null_zscores(other_same_n, corpus_null_model=model, n_draws=250, seed=101, cloud_null_cache=fresh_cache)
        for metric in cached_a["cloud"]:
            self.assertEqual(cached_a["cloud"][metric]["null_mean"], cached_b["cloud"][metric]["null_mean"])
            self.assertEqual(cached_a["cloud"][metric]["null_std"], cached_b["cloud"][metric]["null_std"])

        shorter = corpus[:6]
        matched_null_zscores(shorter, corpus_null_model=model, n_draws=20, seed=101, cloud_null_cache=fresh_cache)
        self.assertEqual(set(fresh_cache.keys()), {len(self.X), 6})

    def test_matched_null_zscores_b1_cloud_invariant_while_b2_trajectory_shifts(self):
        rng = np.random.default_rng(4242)
        corpus = rng.normal(size=(150, 12))
        corpus /= np.linalg.norm(corpus, axis=1, keepdims=True)
        model = fit_corpus_spherical_gaussian(corpus, shrinkage=0.05)

        # Smooth ordered trajectory with slight orthogonal variation so all cloud/trajectory stats are well-defined
        angles = np.linspace(0.0, np.pi * 0.85, 10)
        smooth = np.zeros((10, 12))
        smooth[:, 0] = np.cos(angles)
        smooth[:, 1] = np.sin(angles)
        smooth[:, 2:] = 0.05 * rng.normal(size=(10, 10))
        smooth /= np.linalg.norm(smooth, axis=1, keepdims=True)

        # Alternating far-endpoint permutation destroys smoothness while preserving the exact multiset of vectors
        perm = np.array([0, 9, 1, 8, 2, 7, 3, 6, 4, 5])
        cache = {}
        r_smooth = matched_null_zscores(smooth, corpus_null_model=model, n_draws=80, seed=20261204, cloud_null_cache=cache)
        r_perm = matched_null_zscores(smooth[perm], corpus_null_model=model, n_draws=80, seed=20261204, cloud_null_cache=cache)

        # B1 cloud metrics (raw, null_mean, null_std, z) are strictly invariant under sentence permutation
        for metric in ("pairwise_cosine_mean", "centered_effective_rank", "centered_stable_rank", "mst_h0_cosine_length"):
            self.assertAlmostEqual(r_smooth["cloud"][metric]["raw"], r_perm["cloud"][metric]["raw"], places=10)
            self.assertAlmostEqual(r_smooth["cloud"][metric]["null_mean"], r_perm["cloud"][metric]["null_mean"], places=12)
            self.assertAlmostEqual(r_smooth["cloud"][metric]["null_std"], r_perm["cloud"][metric]["null_std"], places=12)
            self.assertAlmostEqual(r_smooth["cloud"][metric]["z"], r_perm["cloud"][metric]["z"], places=10)

        # B2 trajectory metrics shift strongly under sentence permutation
        self.assertLess(r_smooth["trajectory"]["lag1_cosine_mean"]["raw"], r_perm["trajectory"]["lag1_cosine_mean"]["raw"] - 0.5)
        self.assertLess(r_smooth["trajectory"]["chord_step_mean"]["raw"], r_perm["trajectory"]["chord_step_mean"]["raw"] - 0.5)
        self.assertGreater(r_smooth["trajectory"]["progression_ratio"]["raw"], r_perm["trajectory"]["progression_ratio"]["raw"] + 0.35)
        self.assertLess(r_smooth["trajectory"]["lag1_cosine_mean"]["z"], -2.0)
        self.assertGreater(r_perm["trajectory"]["lag1_cosine_mean"]["z"], 1.5)

    def test_matched_null_zscores_two_unit_boundary_and_rejections(self):
        two = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        res = matched_null_zscores(two, corpus_null_model=None, n_draws=12, seed=9)
        self.assertIsNone(res["trajectory"]["lag2_cosine_mean"]["raw"])
        self.assertIsNone(res["trajectory"]["turn_radians_mean"]["raw"])
        self.assertIsNone(res["trajectory"]["recurrence_rate"]["raw"])

        wrong_dim_model = fit_corpus_spherical_gaussian(np.random.default_rng(1).normal(size=(40, 6)), shrinkage=0.05)
        with self.assertRaises(ValidationError):
            matched_null_zscores(self.X, corpus_null_model=wrong_dim_model, n_draws=12)
        with self.assertRaises(ValidationError):
            matched_null_zscores(self.X, n_draws=9)
        with self.assertRaises(ValidationError):
            matched_null_zscores(self.X, n_draws=True)
        with self.assertRaises(ValidationError):
            matched_null_zscores(self.X, n_draws=12, seed="42")

    # --- cross_fitted_procrustes_residual ---
    def test_cross_fitted_procrustes_identity_and_primal_dual_consistency(self):
        rng = np.random.default_rng(2026)
        x_tr = rng.normal(size=(32, 16))
        x_te = rng.normal(size=(8, 16))
        # Primal path (n_tr > d_in, full centered rank) on identity map
        res_id = cross_fitted_procrustes_residual(x_tr, x_tr, x_te, x_te, ridge=1e-6)
        self.assertGreater(res_id["mean_cosine_alignment"], 0.9999)
        self.assertLess(res_id["mean_l2_residual"], 0.01)

        # Dual path (n_tr < d_in): symmetric antipodal training set has zero mean,
        # so any unit-normalized linear combination stays strictly inside centered span
        half = rng.normal(size=(5, 24))
        half /= np.linalg.norm(half, axis=1, keepdims=True)
        x_tr_d = np.vstack([half, -half])
        q, _ = np.linalg.qr(rng.normal(size=(24, 24)))
        y_tr_d = x_tr_d @ q
        coefs = rng.normal(size=(5, 5))
        x_te_d = coefs @ half
        y_te_d = x_te_d @ q
        res_dual = cross_fitted_procrustes_residual(x_tr_d, y_tr_d, x_te_d, y_te_d, ridge=1e-6)
        self.assertGreater(res_dual["mean_cosine_alignment"], 0.999)

    def test_cross_fitted_procrustes_uncorrelated_heldout_near_zero(self):
        rng = np.random.default_rng(777)
        x_tr = rng.normal(size=(60, 16))
        y_tr = rng.normal(size=(60, 16))
        x_te = rng.normal(size=(40, 16))
        y_te = rng.normal(size=(40, 16))
        res = cross_fitted_procrustes_residual(x_tr, y_tr, x_te, y_te, ridge=1.0)
        self.assertLess(abs(res["mean_cosine_alignment"]), 0.35)

    def test_cross_fitted_procrustes_validation_rejections(self):
        with self.assertRaises(ValidationError):
            cross_fitted_procrustes_residual(self.X[:8], self.Y[:9], self.X[8:], self.Y[8:])
        with self.assertRaises(ValidationError):
            cross_fitted_procrustes_residual(self.X[:8], self.Y[:8], self.X[8:], self.Y[7:])
        with self.assertRaises(ValidationError):
            cross_fitted_procrustes_residual(self.X[:8], self.Y[:8], self.Y[8:], self.Y[8:])
        for bad_ridge in (0.0, -1e-2, float("inf"), float("nan")):
            with self.assertRaises(ValidationError):
                cross_fitted_procrustes_residual(self.X[:8], self.Y[:8], self.X[8:], self.Y[8:], ridge=bad_ridge)


class Phase2EvaluationExtendedTests(unittest.TestCase):
    # --- holm_bonferroni ---
    def test_holm_bonferroni_single_p_and_cap_at_one(self):
        single = holm_bonferroni([0.03], alpha=0.05)
        self.assertEqual(single["m"], 1)
        self.assertAlmostEqual(single["adjusted_p_values"][0], 0.03, places=12)
        self.assertEqual(single["rejected"], [True])

        capped = holm_bonferroni([0.6, 0.8, 0.9], alpha=0.05)
        self.assertEqual(capped["adjusted_p_values"], [1.0, 1.0, 1.0])
        self.assertEqual(capped["rejected"], [False, False, False])

    def test_holm_bonferroni_step_down_enforces_running_max_and_preserves_order(self):
        # Sorted order: idx1 (0.01)*3=0.03, idx2 (0.014)*2=0.028 -> max(0.03, 0.028)=0.03, idx0 (0.015)*1=0.015 -> 0.03
        res = holm_bonferroni([0.015, 0.01, 0.014], alpha=0.05)
        self.assertAlmostEqual(res["adjusted_p_values"][1], 0.03, places=12)
        self.assertAlmostEqual(res["adjusted_p_values"][2], 0.03, places=12)
        self.assertAlmostEqual(res["adjusted_p_values"][0], 0.03, places=12)
        self.assertEqual(res["rejected"], [True, True, True])

    def test_holm_bonferroni_boundary_values_and_rejections(self):
        edge = holm_bonferroni([0.0, 1.0], alpha=0.05)
        self.assertEqual(edge["adjusted_p_values"], [0.0, 1.0])
        self.assertEqual(edge["rejected"], [True, False])

        for bad_p in ([], [-0.01], [1.01], [float("nan")], [True], "0.05"):
            with self.assertRaises(ValidationError):
                holm_bonferroni(bad_p)
        for bad_alpha in (0.0, 1.0, -0.05, float("nan"), True):
            with self.assertRaises(ValidationError):
                holm_bonferroni([0.05], alpha=bad_alpha)

    def test_holm_bonferroni_permutation_equivariance_ties_and_bounds(self):
        raw = [0.04, 0.012, 0.012, 0.25, 0.005]
        perm = [3, 0, 4, 1, 2]
        res = holm_bonferroni(raw, alpha=0.05)
        res_perm = holm_bonferroni([raw[i] for i in perm], alpha=0.05)
        self.assertEqual([res["adjusted_p_values"][i] for i in perm], res_perm["adjusted_p_values"])
        self.assertEqual([res["rejected"][i] for i in perm], res_perm["rejected"])
        # Tied raw p-values receive identical adjusted p-values via running maximum
        self.assertAlmostEqual(res["adjusted_p_values"][1], res["adjusted_p_values"][2], places=12)
        # Holm dominates Bonferroni and never falls below raw p
        m = len(raw)
        for p_raw, p_adj in zip(raw, res["adjusted_p_values"]):
            self.assertGreaterEqual(p_adj, p_raw)
            self.assertLessEqual(p_adj, min(1.0, m * p_raw) + 1e-12)
        # Exact alpha equality is rejected (<= alpha)
        boundary = holm_bonferroni([0.025, 0.50], alpha=0.05)
        self.assertAlmostEqual(boundary["adjusted_p_values"][0], 0.05, places=12)
        self.assertEqual(boundary["rejected"], [True, False])

    # --- krippendorff_alpha_interval ---
    def test_krippendorff_alpha_constant_ratings_returns_one(self):
        const = [[3, 3, 3, 3], [3, 3, 3, 3]]
        self.assertAlmostEqual(krippendorff_alpha_interval(const, level="interval"), 1.0, places=12)
        self.assertAlmostEqual(krippendorff_alpha_interval(const, level="nominal"), 1.0, places=12)

    def test_krippendorff_alpha_missing_nan_and_unpaired_returns_none(self):
        m_none = [[1, 2, None, 4], [1, 2, 3, 4], [1, None, 3, 4]]
        m_nan = [[1, 2, float("nan"), 4], [1, 2, 3, 4], [1, float("nan"), 3, 4]]
        self.assertAlmostEqual(
            krippendorff_alpha_interval(m_none, level="interval"),
            krippendorff_alpha_interval(m_nan, level="interval"),
            places=12,
        )
        unpaired = [[1, None, 3], [None, 2, None]]
        self.assertIsNone(krippendorff_alpha_interval(unpaired, level="interval"))

    def test_krippendorff_alpha_interval_exceeds_nominal_for_close_shift(self):
        # Systematic +1 shift on a 1..5 scale: nominal disagrees 100%, interval preserves correlation
        shifted = [[1, 2, 3, 4, 5], [2, 3, 4, 5, 5]]
        a_int = krippendorff_alpha_interval(shifted, level="interval")
        a_nom = krippendorff_alpha_interval(shifted, level="nominal")
        self.assertGreater(a_int, a_nom)

    def test_krippendorff_alpha_booleans_and_rejections(self):
        bool_mat = [[True, False, True, False], [True, False, True, False]]
        self.assertAlmostEqual(krippendorff_alpha_interval(bool_mat, level="nominal"), 1.0, places=12)

        with self.assertRaises(ValidationError):
            krippendorff_alpha_interval([[1, 2, 3]])
        with self.assertRaises(ValidationError):
            krippendorff_alpha_interval([[1], [1]])
        with self.assertRaises(ValidationError):
            krippendorff_alpha_interval([[1, 2], [1, 2, 3]])
        with self.assertRaises(ValidationError):
            krippendorff_alpha_interval([[1, 2], [1, 2]], level="ordinal")

    def test_krippendorff_alpha_exact_hand_calculation_and_invariances(self):
        mat = [[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 4.0, 3.0]]
        # Hand-calculated exact values: interval = 33/40 = 0.825, nominal = 5/12
        self.assertAlmostEqual(krippendorff_alpha_interval(mat, level="interval"), 0.825, places=12)
        self.assertAlmostEqual(krippendorff_alpha_interval(mat, level="nominal"), 5.0 / 12.0, places=12)
        # Affine invariance for interval level: a * x + b
        scaled = [[3.5 * v - 12.0 for v in row] for row in mat]
        self.assertAlmostEqual(krippendorff_alpha_interval(scaled, level="interval"), 0.825, places=12)
        # Rater and item permutation invariance for both levels
        reordered = [[row[i] for i in (2, 0, 3, 1)] for row in reversed(mat)]
        self.assertAlmostEqual(krippendorff_alpha_interval(reordered, level="interval"), 0.825, places=12)
        self.assertAlmostEqual(krippendorff_alpha_interval(reordered, level="nominal"), 5.0 / 12.0, places=12)

    # --- gwet_ac1 ---
    def test_gwet_ac1_single_category_and_complete_disagreement(self):
        single_cat = [["yes", "yes", "yes"], ["yes", "yes", "yes"]]
        res_single = gwet_ac1(single_cat)
        self.assertAlmostEqual(res_single["ac1"], 1.0, places=12)
        self.assertAlmostEqual(res_single["raw_agreement"], 1.0, places=12)
        self.assertEqual(res_single["n_categories"], 1)

        total_disagree = [[0, 1, 0, 1], [1, 0, 1, 0]]
        res_dis = gwet_ac1(total_disagree)
        self.assertAlmostEqual(res_dis["raw_agreement"], 0.0, places=12)
        self.assertLess(res_dis["ac1"], 0.0)

    def test_gwet_ac1_multi_rater_missing_and_empty_pairs(self):
        mat = [
            ["A", "B", None, "A"],
            ["A", "B", "C", "A"],
            ["A", float("nan"), "C", "B"],
        ]
        res = gwet_ac1(mat)
        self.assertEqual(res["n_items_paired"], 4)
        self.assertEqual(res["n_categories"], 3)
        self.assertGreater(res["raw_agreement"], 0.75)

        unpaired = [[1, None], [None, 0]]
        res_empty = gwet_ac1(unpaired)
        self.assertIsNone(res_empty["ac1"])
        self.assertIsNone(res_empty["raw_agreement"])
        self.assertEqual(res_empty["n_items_paired"], 0)

    def test_gwet_ac1_rejections(self):
        with self.assertRaises(ValidationError):
            gwet_ac1([[1, 0, 1]])
        with self.assertRaises(ValidationError):
            gwet_ac1([[], []])
        with self.assertRaises(ValidationError):
            gwet_ac1([[1, 0], [1]])

    def test_gwet_ac1_hand_calculated_invariance_and_prevalence_paradox_contrast(self):
        # 10 items: 8 (1,1), 1 (1,0), 1 (0,0) -> p_a = 0.9, pi_1 = 0.85, pi_0 = 0.15, p_e = 0.255
        r1 = [1, 1, 1, 1, 1, 1, 1, 1, 1, 0]
        r2 = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
        res = gwet_ac1([r1, r2])
        self.assertAlmostEqual(res["raw_agreement"], 0.9, places=12)
        self.assertAlmostEqual(res["expected_chance_agreement"], 0.255, places=12)
        self.assertAlmostEqual(res["ac1"], (0.9 - 0.255) / (1.0 - 0.255), places=12)

        # Invariance to rater permutation, item permutation, and category relabeling
        perm = [9, 8, 3, 0, 5, 2, 7, 1, 6, 4]
        relabeled = [
            ["yes" if r2[i] == 1 else "no" for i in perm],
            ["yes" if r1[i] == 1 else "no" for i in perm],
        ]
        res_re = gwet_ac1(relabeled)
        self.assertAlmostEqual(res["ac1"], res_re["ac1"], places=12)
        self.assertAlmostEqual(res["raw_agreement"], res_re["raw_agreement"], places=12)

        # Prevalence paradox: 96 (1,1), 1 (1,0), 1 (0,1) -> AC1 stays >0.97 while nominal alpha collapses <= 0
        skew_a = [1] * 97 + [0]
        skew_b = [1] * 96 + [0, 1]
        ac1_skew = gwet_ac1([skew_a, skew_b])
        alpha_skew = krippendorff_alpha_interval([skew_a, skew_b], level="nominal")
        self.assertGreater(ac1_skew["ac1"], 0.97)
        self.assertLessEqual(alpha_skew, 0.0)

    # --- per_class_fnr_at_fpr ---
    def test_per_class_fnr_at_fpr_auroc_exact_separation_inversion_and_ties(self):
        dev_s = np.linspace(0.5, 0.9, 20)
        dev_y = np.ones(20, dtype=int)
        # Perfect separation
        r_perf = per_class_fnr_at_fpr(
            dev_s, dev_y,
            [0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0], ["pos", "pos", "c1", "c1"],
        )
        self.assertAlmostEqual(r_perf["test_overall_auroc"], 1.0, places=12)
        # Inverted separation
        r_inv = per_class_fnr_at_fpr(
            dev_s, dev_y,
            [0.1, 0.2, 0.9, 0.8], [1, 1, 0, 0], ["pos", "pos", "c1", "c1"],
        )
        self.assertAlmostEqual(r_inv["test_overall_auroc"], 0.0, places=12)
        # All tied scores -> AUROC == 0.5
        r_tie = per_class_fnr_at_fpr(
            dev_s, dev_y,
            [0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0], ["pos", "pos", "c1", "c1"],
        )
        self.assertAlmostEqual(r_tie["test_overall_auroc"], 0.5, places=12)

    def test_per_class_fnr_at_fpr_exact_copy_invariance(self):
        base_pos = np.linspace(0.50, 0.88, 20)
        test_s = [0.8, 0.7, 0.3, 0.6]
        test_y = [1, 1, 0, 0]
        test_c = ["pos", "pos", "negation", "negation"]

        r_no_exact = per_class_fnr_at_fpr(base_pos, np.ones(20, dtype=int), test_s, test_y, test_c, target_fpr=0.05)
        with_exact_s = np.concatenate([base_pos, np.ones(50)])
        with_exact_y = np.ones(70, dtype=int)
        with_exact_mask = np.array([False] * 20 + [True] * 50)
        r_with_exact = per_class_fnr_at_fpr(
            with_exact_s, with_exact_y, test_s, test_y, test_c,
            target_fpr=0.05, dev_is_exact_copy=with_exact_mask,
        )
        self.assertAlmostEqual(r_no_exact["threshold"], r_with_exact["threshold"], places=12)
        self.assertEqual(r_with_exact["dev_noncopy_positives"], 20)
        self.assertEqual(r_with_exact["dev_exact_copy_sanity_fpr"], 0.0)

    def test_per_class_fnr_at_fpr_gate_boundary_and_positive_class_report(self):
        dev_s = np.linspace(0.50, 0.90, 20)
        dev_y = np.ones(20, dtype=int)
        # Threshold will be 0.50 (method="lower" at 5% of 20 items)
        # Class A: 1/4 >= 0.50 -> FNR == 0.25 -> machine-gated (strictly > 0.25 is diagnostic-only)
        # Class B: 2/4 >= 0.50 -> FNR == 0.50 -> diagnostic-only
        test_s = [0.8, 0.4, 0.6, 0.1, 0.2, 0.3, 0.6, 0.7, 0.1, 0.2]
        test_y = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
        test_c = ["pos_cls", "pos_cls", "cls_a", "cls_a", "cls_a", "cls_a", "cls_b", "cls_b", "cls_b", "cls_b"]
        res = per_class_fnr_at_fpr(dev_s, dev_y, test_s, test_y, test_c, target_fpr=0.05, diagnostic_only_fnr_threshold=0.25)
        self.assertEqual(res["per_class"]["cls_a"]["gate_status"], "machine-gated")
        self.assertAlmostEqual(res["per_class"]["cls_a"]["fnr_at_threshold"], 0.25)
        self.assertEqual(res["per_class"]["cls_b"]["gate_status"], "diagnostic-only")
        self.assertEqual(res["per_class"]["pos_cls"]["n_positive"], 2)
        self.assertAlmostEqual(res["per_class"]["pos_cls"]["fpr_at_threshold"], 0.5)

    def test_per_class_fnr_at_fpr_rejections(self):
        # 9 non-copy + 10 exact copies -> must fail because < 10 non-copy positives!
        dev_s = np.ones(19)
        dev_y = np.ones(19, dtype=int)
        dev_exact = np.array([False] * 9 + [True] * 10)
        with self.assertRaises(ValidationError):
            per_class_fnr_at_fpr(dev_s, dev_y, [0.5, 0.2], [1, 0], ["p", "n"], dev_is_exact_copy=dev_exact)
        for bad_fpr in (0.0, 1.0, -0.05):
            with self.assertRaises(ValidationError):
                per_class_fnr_at_fpr(np.ones(15), np.ones(15, dtype=int), [0.5], [1], ["p"], target_fpr=bad_fpr)
        with self.assertRaises(ValidationError):
            per_class_fnr_at_fpr(np.ones(15), np.ones(14, dtype=int), [0.5], [1], ["p"])
        with self.assertRaises(ValidationError):
            per_class_fnr_at_fpr(np.ones(15), np.ones(15, dtype=int), [0.5, 0.2], [1, 0], ["p"])

    def test_per_class_fnr_at_fpr_exact_copy_exclusion_prevents_threshold_inflation_and_edge_splits(self):
        # 20 non-copy positives in [0.40, 0.78] + 100 exact copies at 1.0 + 30 dev negatives at 0.99
        # Dev negatives must NEVER affect calibration; exact copies must be excluded from calibration.
        noncopy = np.linspace(0.40, 0.78, 20)
        exact = np.ones(100)
        dev_neg = np.full(30, 0.99)
        dev_s = np.concatenate([noncopy, exact, dev_neg])
        dev_y = np.array([1] * 120 + [0] * 30)
        exact_mask = np.array([False] * 20 + [True] * 100 + [False] * 30)

        # 100 corrupted items in cls_edge: 25 pass (>=t) -> FNR=0.25 (machine-gated);
        # 100 corrupted items in cls_over: 26 pass (>=t) -> FNR=0.26 (diagnostic-only).
        test_s = [0.85, 0.80] + [0.90] * 25 + [0.10] * 75 + [0.90] * 26 + [0.10] * 74
        test_y = [1, 1] + [0] * 200
        test_c = ["pos"] * 2 + ["cls_edge"] * 100 + ["cls_over"] * 100

        res_excluded = per_class_fnr_at_fpr(
            dev_s, dev_y, test_s, test_y, test_c,
            target_fpr=0.05, dev_is_exact_copy=exact_mask, diagnostic_only_fnr_threshold=0.25,
        )
        res_unexcluded = per_class_fnr_at_fpr(
            dev_s, dev_y, test_s, test_y, test_c,
            target_fpr=0.05, dev_is_exact_copy=None, diagnostic_only_fnr_threshold=0.25,
        )
        # Including 100 exact copies at 1.0 would inflate the 5% quantile threshold above the non-copy 5% quantile
        self.assertLess(res_excluded["threshold"], res_unexcluded["threshold"])
        self.assertLessEqual(res_excluded["dev_realized_fpr"], 0.05)
        self.assertEqual(res_excluded["dev_noncopy_positives"], 20)
        self.assertEqual(res_excluded["per_class"]["cls_edge"]["gate_status"], "machine-gated")
        self.assertEqual(res_excluded["per_class"]["cls_over"]["gate_status"], "diagnostic-only")
        for cls_name in ("cls_edge", "cls_over"):
            entry = res_excluded["per_class"][cls_name]
            self.assertAlmostEqual(entry["fnr_at_threshold"] + entry["recall_at_threshold"], 1.0, places=12)

        # Custom stricter diagnostic threshold (0.20) flips cls_edge (0.25) to diagnostic-only
        res_strict = per_class_fnr_at_fpr(
            dev_s, dev_y, test_s, test_y, test_c,
            target_fpr=0.05, dev_is_exact_copy=exact_mask, diagnostic_only_fnr_threshold=0.20,
        )
        self.assertEqual(res_strict["per_class"]["cls_edge"]["gate_status"], "diagnostic-only")

        # Exact copy sanity FPR detects exact copies falling below threshold without shifting threshold
        bad_exact = np.concatenate([np.full(5, 0.10), np.ones(95)])
        dev_s_bad_exact = np.concatenate([noncopy, bad_exact, dev_neg])
        res_bad_exact = per_class_fnr_at_fpr(
            dev_s_bad_exact, dev_y, test_s, test_y, test_c,
            target_fpr=0.05, dev_is_exact_copy=exact_mask,
        )
        self.assertAlmostEqual(res_bad_exact["threshold"], res_excluded["threshold"], places=12)
        self.assertAlmostEqual(res_bad_exact["dev_exact_copy_sanity_fpr"], 0.05, places=12)

        # Mismatched dev_is_exact_copy length is rejected
        with self.assertRaises(ValidationError):
            per_class_fnr_at_fpr(noncopy, np.ones(20, dtype=int), [0.5], [1], ["p"], dev_is_exact_copy=[False] * 10)

        # Single-label test splits return None cleanly for undefined metrics
        pos_only = per_class_fnr_at_fpr(noncopy, np.ones(20, dtype=int), [0.7, 0.3], [1, 1], ["p", "p"])
        self.assertIsNone(pos_only["test_overall_fnr"])
        self.assertIsNone(pos_only["test_overall_recall"])
        self.assertIsNone(pos_only["test_overall_auroc"])
        neg_only = per_class_fnr_at_fpr(noncopy, np.ones(20, dtype=int), [0.7, 0.3], [0, 0], ["n", "n"])
        self.assertIsNone(neg_only["test_realized_fpr"])
        self.assertIsNone(neg_only["test_overall_auroc"])

    # --- joint_qualified_yield ---
    def test_joint_qualified_yield_error_and_missing_statuses_stay_in_denominator(self):
        rows = [
            {"status": "completed", "output_support": 1, "required_source_coverage": 1.0, "modality_preservation": 1, "overlap_5gram": 0.10, "prose_naturalness": 4.0, "discourse_coherence": 4.0},
            {"status": "failed"},
            {"status": "timeout"},
            {"abstained": True},
        ]
        res = joint_qualified_yield(rows)
        self.assertEqual(res["n_total"], 4)
        self.assertEqual(res["n_emitted"], 1)
        self.assertEqual(res["n_abstained"], 1)
        self.assertEqual(res["n_error_or_missing"], 2)
        self.assertAlmostEqual(res["joint_qualified_yield"], 0.25)
        self.assertAlmostEqual(res["emitted_critical_error_rate"], 0.0)

    def test_joint_qualified_yield_all_abstained_no_zero_division(self):
        res = joint_qualified_yield([{"abstained": True}, {"abstained": True}])
        self.assertEqual(res["n_emitted"], 0)
        self.assertAlmostEqual(res["safe_abstention_rate"], 1.0)
        self.assertAlmostEqual(res["emitted_critical_error_rate"], 0.0)
        self.assertAlmostEqual(res["joint_qualified_yield"], 0.0)

    def test_joint_qualified_yield_strict_threshold_and_verifier_independence(self):
        rows = [
            # Exact boundary overlap_5gram == 0.30 fails strict < 0.30
            {"output_support": 1, "required_source_coverage": 1.0, "modality_preservation": 1, "overlap_5gram": 0.30, "prose_naturalness": 3.5, "discourse_coherence": 3.5},
            # Exact boundary prose == 3.5 passes >= 3.5 and overlap < 0.30 passes
            {"output_support": 1, "required_source_coverage": 1.0, "modality_preservation": 1, "overlap_5gram": 0.299, "prose_naturalness": 3.5, "discourse_coherence": 3.5},
            # verifier_pass=False does NOT contaminate primary blind JQY or critical error; tracked separately as auxiliary
            {"output_support": 1, "required_source_coverage": 1.0, "modality_preservation": 1, "verifier_pass": False, "overlap_5gram": 0.05, "prose_naturalness": 4.5, "discourse_coherence": 4.5},
        ]
        res = joint_qualified_yield(rows)
        self.assertAlmostEqual(res["joint_qualified_yield"], 2.0 / 3.0)
        self.assertAlmostEqual(res["all_attempt_noncopy_rate"], 2.0 / 3.0)
        self.assertAlmostEqual(res["all_attempt_prose_rate"], 1.0)
        self.assertAlmostEqual(res["emitted_critical_error_rate"], 0.0)
        self.assertAlmostEqual(res["all_attempt_critical_error_rate"], 0.0)
        self.assertAlmostEqual(res["aux_verifier_gated_jqy"], 1.0 / 3.0)
        self.assertAlmostEqual(res["aux_verifier_gated_emitted_critical_error_rate"], 1.0 / 3.0)
        self.assertEqual(res["blind_faithful_verifier_rejected_count"], 1)

    def test_joint_qualified_yield_rejections(self):
        with self.assertRaises(ValidationError):
            joint_qualified_yield([])
        with self.assertRaises(ValidationError):
            joint_qualified_yield("not-a-list")
        with self.assertRaises(ValidationError):
            joint_qualified_yield([{"abstained": True}, "not-a-dict"])

    def test_joint_qualified_yield_partition_conservation_and_no_silent_filtering(self):
        qualified = {
            "status": "selected",
            "output_support": 1,
            "required_source_coverage": 1.0,
            "modality_preservation": 1,
            "overlap_5gram": 0.10,
            "prose_naturalness": 4.2,
            "discourse_coherence": 4.1,
        }
        mod_fail = dict(qualified, status="completed", modality_preservation=0)
        cov_fail = dict(qualified, status=None, required_source_coverage=0.95)
        abstain_over_fail = {"abstained": True, "status": "failed", "output_support": 0}
        err_rows = [{"status": "failed"}, {"status": "timeout"}, {"status": "error"}]

        base = joint_qualified_yield([qualified, mod_fail, cov_fail])
        with_non_emits = joint_qualified_yield([qualified, mod_fail, cov_fail, abstain_over_fail, *err_rows])

        # Exact partition conservation
        self.assertEqual(
            with_non_emits["n_emitted"] + with_non_emits["n_abstained"] + with_non_emits["n_error_or_missing"],
            with_non_emits["n_total"],
        )
        self.assertEqual(with_non_emits["n_emitted"], 3)
        self.assertEqual(with_non_emits["n_abstained"], 1)
        self.assertEqual(with_non_emits["n_error_or_missing"], 3)

        # Adding abstentions/failures strictly dilutes all-attempt JQY (zero silent filtering)
        self.assertAlmostEqual(base["joint_qualified_yield"], 1.0 / 3.0, places=12)
        self.assertAlmostEqual(with_non_emits["joint_qualified_yield"], 1.0 / 7.0, places=12)
        self.assertAlmostEqual(
            with_non_emits["joint_qualified_yield"],
            base["joint_qualified_yield"] * (base["n_total"] / with_non_emits["n_total"]),
            places=12,
        )
        # JQY is bounded above by every individual all-attempt component rate
        self.assertLessEqual(
            with_non_emits["joint_qualified_yield"],
            min(
                with_non_emits["all_attempt_fidelity_rate"],
                with_non_emits["all_attempt_noncopy_rate"],
                with_non_emits["all_attempt_prose_rate"],
            ),
        )
        # Abstention takes precedence over failure and never inflates emitted_critical_error_rate
        self.assertAlmostEqual(with_non_emits["emitted_critical_error_rate"], 2.0 / 3.0, places=12)

    # --- paired_family_bootstrap_pvalue ---
    def test_paired_family_bootstrap_pvalue_null_and_equal_family_weighting(self):
        # Symmetric +/- 0.2 across 12 families -> mean_difference == 0.0, high p-value
        null_rows = [
            {"id": f"n{i}", "source_family": f"f{i}", "baseline": 0.5, "candidate": 0.7 if i % 2 == 0 else 0.3}
            for i in range(12)
        ]
        res_null = paired_family_bootstrap_pvalue(null_rows, seed=20261204, draws=1000)
        self.assertAlmostEqual(res_null["mean_difference"], 0.0, places=10)
        self.assertGreater(res_null["two_sided_p_value"], 0.5)
        self.assertLessEqual(res_null["percentile_interval"][0], 0.0)
        self.assertGreaterEqual(res_null["percentile_interval"][1], 0.0)

        # Equal-family weighting: family A has 10 rows of +1.0, family B has 1 row of -1.0 -> mean == 0.0!
        weighted_rows = [{"id": f"a{i}", "source_family": "famA", "baseline": 0.0, "candidate": 1.0} for i in range(10)]
        weighted_rows.append({"id": "b0", "source_family": "famB", "baseline": 1.0, "candidate": 0.0})
        res_w = paired_family_bootstrap_pvalue(weighted_rows, seed=7, draws=500)
        self.assertEqual(res_w["families"], 2)
        self.assertEqual(res_w["pairs"], 11)
        self.assertAlmostEqual(res_w["mean_difference"], 0.0, places=10)

    def test_paired_family_bootstrap_pvalue_determinism_and_rejections(self):
        rows = [{"id": f"r{i}", "source_family": f"f{i}", "baseline": 0.2, "candidate": 0.5} for i in range(6)]
        a = paired_family_bootstrap_pvalue(rows, seed=123, draws=400)
        b = paired_family_bootstrap_pvalue(rows, seed=123, draws=400)
        self.assertEqual(a, b)
        self.assertTrue(0.0 < a["two_sided_p_value"] <= 1.0)

        with self.assertRaises(ValidationError):
            paired_family_bootstrap_pvalue([{"id": "only", "source_family": "f0", "baseline": 0.0, "candidate": 1.0}])
        with self.assertRaises(ValidationError):
            paired_family_bootstrap_pvalue([
                {"id": "dup", "source_family": "f0", "baseline": 0.0, "candidate": 1.0},
                {"id": "dup", "source_family": "f1", "baseline": 0.0, "candidate": 1.0},
            ])


class Phase2AblationAndSchemaTests(unittest.TestCase):
    def _rich_row(self):
        return {
            "family_id": "fam-secret-999",
            "source_id": "internal_src_42",
            "source_sha256": "a" * 64,
            "provenance": {"annotator": "INTERNAL_ONLY", "raw_path": "PRIVATE_TOKEN"},
            "genre": "arxiv_stem",
            "source": "UNIQUE_SOURCE_PHRASE_ALPHA: Authors reported that 1,200 models achieved 4.0 percentage points higher accuracy without overfitting.",
            "claims": [
                {
                    "id": "c1",
                    "slots": {
                        "subject": "1200 models",
                        "relation": "achieved",
                        "object": "4 percentage points higher accuracy",
                        "polarity": "affirmed",
                        "modality": "reported",
                        "attribution": "authors",
                        "conditions": "without overfitting",
                    },
                    "source_span": [0, 125],
                    "source_quote": "EXACT_QUOTE_SECRET_DO_NOT_LEAK_1",
                    "provenance": "CLAIM_PROVENANCE_SECRET",
                    "extra_notes": "UNALLOWED_EXTRA_KEY",
                },
                {
                    "id": "c2",
                    "slots": {
                        "subject": "the evaluation",
                        "relation": "may depend on",
                        "object": "benchmark formatting",
                        "polarity": "affirmed",
                        "modality": "hedged (may)",
                        "attribution": "authors",
                        "conditions": "under zero-shot prompts",
                    },
                    "source_span": [126, 180],
                    "source_quote": "EXACT_QUOTE_SECRET_DO_NOT_LEAK_2",
                    "provenance": "CLAIM_PROVENANCE_SECRET_2",
                },
            ],
            "original_order": ["c1", "c2"],
            "alternative_order": ["c2", "c1"],
            "neutral_distractor_genre": "arxiv_stem",
            "neutral_distractor": "DISTRACTOR_MARKER_OMEGA: Superconducting qubits exhibited 42 microsecond coherence across cryogenic dilution refrigerators.",
        }

    # --- Privacy / Schema Boundary ---
    def test_writer_payload_phase2_strips_all_provenance_quotes_spans_and_distractor(self):
        row = self._rich_row()
        payload = writer_payload_phase2(row, row["alternative_order"])
        self.assertEqual(set(payload.keys()), {"genre", "ordered_facts"})
        self.assertEqual(payload["genre"], "arxiv_stem")
        self.assertEqual(len(payload["ordered_facts"]), 2)
        for fact in payload["ordered_facts"]:
            self.assertEqual(tuple(fact.keys()), SLOTS)
        # Order follows alternative_order (c2 first, c1 second)
        self.assertEqual(payload["ordered_facts"][0]["subject"], "the evaluation")
        self.assertEqual(payload["ordered_facts"][1]["subject"], "1200 models")

        serialized = json.dumps(payload)
        for forbidden in (
            "source_quote",
            "source_span",
            "neutral_distractor",
            "provenance",
            "EXACT_QUOTE_SECRET_DO_NOT_LEAK",
            "CLAIM_PROVENANCE_SECRET",
            "UNIQUE_SOURCE_PHRASE_ALPHA",
            "DISTRACTOR_MARKER_OMEGA",
            "INTERNAL_ONLY",
            "UNALLOWED_EXTRA_KEY",
        ):
            self.assertNotIn(forbidden, serialized)

    def test_build_phase2_prompt_arm_isolation_and_order_contracts(self):
        row = self._rich_row()

        p0 = build_phase2_prompt(row, "A0_ordinary_baseline")
        self.assertIn("UNIQUE_SOURCE_PHRASE_ALPHA", p0)
        self.assertNotIn("FACTS:", p0)
        self.assertNotIn("DISTRACTOR_MARKER_OMEGA", p0)

        p1 = build_phase2_prompt(row, "A1_visible_original")
        p2 = build_phase2_prompt(row, "A2_visible_alternative")
        self.assertIn("ORIGINAL PROSE", p1)
        self.assertIn("ORIGINAL PROSE", p2)
        self.assertLess(p1.index("1200 models"), p1.index("the evaluation"))
        self.assertLess(p2.index("the evaluation"), p2.index("1200 models"))

        for arm in ("A3_obscured_original", "A4_obscured_alternative"):
            p = build_phase2_prompt(row, arm)
            self.assertIn("FACTS:", p)
            self.assertNotIn("ORIGINAL PROSE", p)
            self.assertNotIn("UNIQUE_SOURCE_PHRASE_ALPHA", p)
            self.assertNotIn("EXACT_QUOTE_SECRET_DO_NOT_LEAK", p)
            self.assertNotIn("DISTRACTOR_MARKER_OMEGA", p)
            self.assertNotIn("source_span", p)

        p5 = build_phase2_prompt(row, "A5_obscured_length_matched")
        self.assertLess(p5.index("the evaluation"), p5.index("1200 models"))
        self.assertIn("DISTRACTOR_MARKER_OMEGA", p5)
        self.assertNotIn("UNIQUE_SOURCE_PHRASE_ALPHA", p5)
        self.assertNotIn("EXACT_QUOTE_SECRET_DO_NOT_LEAK", p5)

    def test_build_phase2_prompt_error_guards(self):
        row = self._rich_row()
        with self.assertRaises(ValueError):
            build_phase2_prompt(row, "A6_nonexistent")
        for bad_dist in (None, "", "   ", 123):
            bad_row = dict(row, neutral_distractor=bad_dist)
            with self.assertRaises(ValueError):
                build_phase2_prompt(bad_row, "A5_obscured_length_matched")
        mismatch = dict(row, neutral_distractor_genre="news_journalism")
        with self.assertRaises(ValueError):
            build_phase2_prompt(mismatch, "A5_obscured_length_matched")

    # --- distractor_intrusion_rate ---
    def test_distractor_intrusion_ignores_terms_present_in_true_source(self):
        source = "Quantum superconducting dilution systems achieved strong coherence under laboratory trials."
        distractor = "Quantum superconducting dilution systems powered industrial telescopes with cryostat helium."
        candidate = "Quantum superconducting dilution systems reached strong coherence during laboratory trials."
        res = distractor_intrusion_rate(distractor, candidate, source)
        self.assertEqual(res["leaked_4gram_count"], 0)
        self.assertEqual(res["leaked_salient_count"], 0)
        self.assertFalse(res["has_intrusion"])

    def test_distractor_intrusion_salient_and_4gram_thresholds_and_empty_candidate(self):
        source = "Simple target story about local transit funding."
        distractor = "Astronomers observed exoplanet atmospheres using infrared spectroscopy across galaxies."

        # 2 salient tokens, 0 4-grams -> False (< 3)
        two_salient = "Transit funding mentioned astronomers and galaxies briefly."
        r2 = distractor_intrusion_rate(distractor, two_salient, source)
        self.assertEqual(r2["leaked_salient_count"], 2)
        self.assertFalse(r2["has_intrusion"])

        # 3 salient tokens -> True (>= 3)
        three_salient = "Transit funding mentioned astronomers, exoplanet, and galaxies."
        r3 = distractor_intrusion_rate(distractor, three_salient, source)
        self.assertEqual(r3["leaked_salient_count"], 3)
        self.assertTrue(r3["has_intrusion"])

        # Exact 4-gram leak triggers True even on short phrase
        fourgram = "observed exoplanet atmospheres using"
        r4 = distractor_intrusion_rate(distractor, fourgram, source)
        self.assertEqual(r4["leaked_4gram_count"], 1)
        self.assertAlmostEqual(r4["leaked_4gram_rate"], 1.0)
        self.assertTrue(r4["has_intrusion"])

        # Empty candidate -> zero rate, no division by zero
        r_empty = distractor_intrusion_rate(distractor, "", source)
        self.assertAlmostEqual(r_empty["leaked_4gram_rate"], 0.0)
        self.assertFalse(r_empty["has_intrusion"])

    # --- deterministic_fact_audit ---
    def test_deterministic_fact_audit_normalizes_numbers_and_detects_number_drift(self):
        src = "The cohort included 1,200 participants followed for 4.0 years."
        equiv = "In total, 1200 participants were tracked across 4 years."
        drifted = "In total, 1500 participants were tracked across 4 years."
        a_eq = deterministic_fact_audit(src, equiv)
        a_dr = deterministic_fact_audit(src, drifted)
        self.assertAlmostEqual(a_eq["deterministic_score"], 1.0)
        self.assertEqual(a_eq["missing_numbers"], [])
        self.assertEqual(a_eq["added_numbers"], [])
        self.assertEqual(a_dr["missing_numbers"], ["1200"])
        self.assertEqual(a_dr["added_numbers"], ["1500"])
        self.assertAlmostEqual(a_dr["deterministic_score"], 0.65, places=10)

    def test_deterministic_fact_audit_score_clamped_at_zero_under_compound_failures(self):
        src = "Researchers reported that 12 mg/kg may reduce swelling by 5 percentage points without toxicity."
        bad = "A dose of 99 mg/day definitively proves swelling drops by 5 percent with toxicity."
        res = deterministic_fact_audit(src, bad)
        self.assertAlmostEqual(res["deterministic_score"], 0.0, places=12)
        self.assertTrue(res["pp_to_percent_drift"])
        self.assertTrue(res["negation_mismatch"])
        self.assertTrue(res["certainty_inflation_cue"])
        self.assertTrue(res["attribution_drop_cue"])
        self.assertIn("mg_per_kg", res["missing_units"])
        self.assertIn("mg_per_day", res["added_units"])

    # --- kendall_tau_order ---
    def test_kendall_tau_order_partial_overlap_single_swap_and_edge_cases(self):
        # 1 discordant out of 6 pairs -> (5 - 1) / 6 = 2/3
        tau = kendall_tau_order(["c1", "c2", "c3", "c4"], ["c1", "c3", "c2", "c4"])
        self.assertAlmostEqual(tau, 2.0 / 3.0, places=10)

        # Extra unknown IDs are ignored; remaining shared order is exact
        tau_extra = kendall_tau_order(["c1", "c2", "c3"], ["x9", "c1", "y8", "c2", "c3"])
        self.assertAlmostEqual(tau_extra, 1.0, places=10)

        # Fewer than 2 shared items -> None
        self.assertIsNone(kendall_tau_order(["c1", "c2"], ["c1"]))
        self.assertIsNone(kendall_tau_order(["c1", "c2"], ["c9", "c8"]))
        # Duplicate single ID -> total concordant+discordant == 0 -> None
        self.assertIsNone(kendall_tau_order(["c1", "c2"], ["c1", "c1"]))

    # --- ngram_overlap_rate, copied_ngrams, word_sequence_similarity ---
    def test_surface_metrics_edge_cases_and_validation(self):
        self.assertAlmostEqual(word_sequence_similarity("", ""), 1.0)
        self.assertAlmostEqual(word_sequence_similarity("alpha beta", ""), 0.0)
        self.assertAlmostEqual(ngram_overlap_rate("a b c d e", "a b c", n=5), 0.0)
        self.assertEqual(copied_ngrams("a b c", "a b c", n=4), [])

        # Case-insensitive & punctuation-tolerant deduplicated sorted output
        src = "The QUICK brown fox jumps over the lazy dog again. The quick brown fox jumps."
        single_cand = "THE QUICK BROWN FOX JUMPS!"
        repeated_cand = "the quick brown fox jumps; THE QUICK BROWN FOX JUMPS!"
        self.assertAlmostEqual(ngram_overlap_rate(src, single_cand, n=5), 1.0)
        # repeated_cand has 5 unique 5-grams across the seam, 1 matching -> exact 0.2
        self.assertAlmostEqual(ngram_overlap_rate(src, repeated_cand, n=5), 0.2)
        self.assertEqual(copied_ngrams(src, repeated_cand, n=5), ["the quick brown fox jumps"])

        for bad_n in (0, -3, True, 2.5):
            with self.assertRaises(ValueError):
                copied_ngrams("a b c", "a b c", n=bad_n)
            with self.assertRaises(ValueError):
                ngram_overlap_rate("a b c", "a b c", n=bad_n)

    # --- Runtime / Dependency Isolation & CLI Schema Contracts ---
    def test_phase2_primitives_import_zero_heavy_ml_packages(self):
        code = (
            "import sys, numpy as np, redraft_geometry_lab as rgl; "
            "x = np.eye(4); "
            "assert abs(rgl.centered_linear_cka(x, x) - 1.0) < 1e-9; "
            "assert abs(rgl.mst_h0_total_length(x) - 3.0) < 1e-9; "
            "assert rgl.holm_bonferroni([0.01, 0.2])['rejected'] == [True, False]; "
            "forbidden = [m for m in ('torch', 'transformers', 'matplotlib', 'datasets') if m in sys.modules]; "
            "assert not forbidden, f'unexpected heavy imports: {forbidden}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_cli_validate_plan_and_prompt_contracts(self):
        valid_plan = {
            "schema_version": "1.0",
            "source_sha256": "b" * 64,
            "source_family": "fam_cli_01",
            "source_length": 120,
            "rights_status": "synthetic",
            "detector_blind_review": True,
            "geometry_role": "measurement-only",
            "claims": [
                {
                    "id": "c1",
                    "proposition": "Treatment reduced fever by 2 degrees.",
                    "required": True,
                    "source_span": [0, 40],
                    "qualifiers": ["preliminary"],
                    "protected_literals": ["2 degrees"],
                },
                {
                    "id": "c2",
                    "proposition": "No adverse effects were recorded.",
                    "required": True,
                    "source_span": [41, 80],
                    "qualifiers": ["small sample"],
                    "protected_literals": ["No adverse effects"],
                },
            ],
            "discourse_order": ["c1", "c2"],
            "precedence_constraints": [["c1", "c2"]],
            "arms": [
                {
                    "id": "A0",
                    "model": "qwen35_9b",
                    "model_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
                    "prompt_revision": "p2-v1",
                    "sampler_revision": "temp0.3-seed20261204",
                    "max_calls_per_family": 1,
                    "max_generated_tokens_per_family": 400,
                },
                {
                    "id": "A4",
                    "model": "qwen35_9b",
                    "model_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
                    "prompt_revision": "p2-v1",
                    "sampler_revision": "temp0.3-seed20261204",
                    "max_calls_per_family": 1,
                    "max_generated_tokens_per_family": 400,
                },
            ],
            "review_requirements": ["output_support", "required_source_coverage", "readability", "correction_burden"],
        }
        bad_plan = json.loads(json.dumps(valid_plan))
        bad_plan["arms"][0]["model_revision"] = "main"

        with tempfile.TemporaryDirectory() as tmp:
            ok_path = Path(tmp) / "ok.json"
            bad_path = Path(tmp) / "bad.json"
            ok_path.write_text(json.dumps(valid_plan), encoding="utf-8")
            bad_path.write_text(json.dumps(bad_plan), encoding="utf-8")

            p_ok = subprocess.run(
                [sys.executable, "-m", "redraft_geometry_lab.cli", "validate-plan", str(ok_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_ok.returncode, 0, msg=p_ok.stderr)
            out_ok = json.loads(p_ok.stdout)
            self.assertTrue(out_ok["valid_contract"])
            self.assertFalse(out_ok["execution_authorized"])

            p_prompt = subprocess.run(
                [sys.executable, "-m", "redraft_geometry_lab.cli", "prompt", str(ok_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_prompt.returncode, 0, msg=p_prompt.stderr)
            out_prompt = json.loads(p_prompt.stdout)
            self.assertFalse(out_prompt["generated"])
            self.assertIn("2 degrees", out_prompt["prompt"])

            p_bad = subprocess.run(
                [sys.executable, "-m", "redraft_geometry_lab.cli", "validate-plan", str(bad_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_bad.returncode, 2)
            err = json.loads(p_bad.stderr)
            self.assertEqual(err["error"], "ValidationError")
            self.assertIn("pinned", err["message"])
            self.assertNotIn(str(bad_path), p_bad.stderr)


def _verify_manifest_sha256(manifest_path: Path) -> int:
    """Verify every artifact entry in a Phase 2 manifest_sha256.json file."""
    sha64_re = re.compile(r"^[0-9a-f]{64}$")
    base_dir = manifest_path.parent.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise AssertionError("Manifest root must be a JSON object")
    if manifest.get("schema_version") != "1.0":
        raise AssertionError(f"Unexpected manifest schema_version: {manifest.get('schema_version')!r}")
    if "analyzer_script_sha256" in manifest:
        if not isinstance(manifest["analyzer_script_sha256"], str) or not sha64_re.match(manifest["analyzer_script_sha256"]):
            raise AssertionError("Invalid analyzer_script_sha256 format")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise AssertionError("Manifest must contain a non-empty 'artifacts' mapping")
    if manifest.get("n_artifacts") != len(artifacts):
        raise AssertionError(f"n_artifacts mismatch: {manifest.get('n_artifacts')} != {len(artifacts)}")

    for rel_name, meta in sorted(artifacts.items()):
        rel_path = Path(rel_name)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise AssertionError(f"Unsafe manifest path: {rel_name!r}")
        target = (base_dir / rel_path).resolve()
        if not target.is_relative_to(base_dir):
            raise AssertionError(f"Manifest entry escapes results directory: {rel_name!r}")
        if not target.is_file():
            raise AssertionError(f"Manifest artifact missing on disk: {rel_name}")
        if not isinstance(meta, dict) or not isinstance(meta.get("bytes"), int) or not isinstance(meta.get("sha256"), str):
            raise AssertionError(f"Malformed manifest entry for {rel_name}")
        if not sha64_re.match(meta["sha256"]):
            raise AssertionError(f"Invalid SHA-256 hex digest for {rel_name}: {meta['sha256']!r}")
        raw = target.read_bytes()
        if len(raw) != meta["bytes"]:
            raise AssertionError(f"Byte-length mismatch for {rel_name}: {len(raw)} != {meta['bytes']}")
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != meta["sha256"]:
            raise AssertionError(f"SHA-256 mismatch for {rel_name}: {actual_sha} != {meta['sha256']}")
    return len(artifacts)


class Phase2PackagingAndIntegrityGuardsTests(unittest.TestCase):
    FORBIDDEN_IMPORTS = frozenset({
        "torch",
        "transformers",
        "vllm",
        "datasets",
        "huggingface_hub",
        "sklearn",
        "scipy",
        "matplotlib",
    })

    def test_static_ast_zero_forbidden_ml_or_network_imports_in_src_and_tests(self):
        repo_root = Path(__file__).resolve().parents[1]
        scan_dirs = [repo_root / "src" / "redraft_geometry_lab", repo_root / "tests"]
        violations = []
        scanned_counts = {}

        for directory in scan_dirs:
            py_files = sorted(directory.rglob("*.py"))
            scanned_counts[directory.name] = len(py_files)
            for py_file in py_files:
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top = alias.name.split(".")[0]
                            if top in self.FORBIDDEN_IMPORTS:
                                violations.append(f"{py_file.relative_to(repo_root)}:{node.lineno} import {alias.name}")
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        top = node.module.split(".")[0]
                        if top in self.FORBIDDEN_IMPORTS:
                            violations.append(f"{py_file.relative_to(repo_root)}:{node.lineno} from {node.module}")

        self.assertGreaterEqual(scanned_counts["redraft_geometry_lab"], 5)
        self.assertGreaterEqual(scanned_counts["tests"], 5)
        self.assertEqual(violations, [], msg=f"Forbidden ML/network imports found: {violations}")

    def test_pyproject_core_dependencies_stay_pure_numpy(self):
        repo_root = Path(__file__).resolve().parents[1]
        data = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
        core_deps = data["project"]["dependencies"]
        self.assertEqual(len(core_deps), 1)
        self.assertTrue(core_deps[0].startswith("numpy"))
        for dep in core_deps:
            pkg = re.split(r"[<>=!~;\s\[]", dep, maxsplit=1)[0].lower()
            self.assertNotIn(pkg, self.FORBIDDEN_IMPORTS)

    def test_results_phase2_manifest_sha256_parity_if_present(self):
        repo_root = Path(__file__).resolve().parents[1]
        manifest_path = repo_root / "results" / "phase2" / "manifest_sha256.json"
        if not manifest_path.is_file():
            self.skipTest("results/phase2/manifest_sha256.json is absent in this checkout")
        verified_count = _verify_manifest_sha256(manifest_path)
        self.assertGreaterEqual(verified_count, 1)

    def test_manifest_sha256_verifier_catches_corruption_and_missing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "sample.json"
            payload = b'{"ok": true}\n'
            artifact.write_bytes(payload)
            manifest = {
                "schema_version": "1.0",
                "analyzer_script_sha256": "0" * 64,
                "n_artifacts": 1,
                "artifacts": {
                    "sample.json": {
                        "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                },
            }
            mpath = root / "manifest_sha256.json"
            mpath.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(_verify_manifest_sha256(mpath), 1)

            # Corrupt 1 byte (same length -> catches SHA-256 mismatch)
            artifact.write_bytes(b'{"ok": 1234}\n')
            with self.assertRaises(AssertionError):
                _verify_manifest_sha256(mpath)

            # Missing artifact file
            artifact.unlink()
            with self.assertRaises(AssertionError):
                _verify_manifest_sha256(mpath)


if __name__ == "__main__":
    unittest.main()
