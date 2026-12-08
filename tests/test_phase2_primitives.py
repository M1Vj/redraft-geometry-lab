"""Pure-NumPy/stdlib unit tests for Phase 2 geometry, statistical, and ablation primitives.

Zero torch/transformers/matplotlib imports so minimum-runtime CI (Python 3.11 + NumPy 2.0)
remains 100% green and offline.
"""
import unittest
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


class Phase2GeometryTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261204)
        self.X = rng.normal(size=(8, 16))
        self.X /= np.linalg.norm(self.X, axis=1, keepdims=True)
        self.Y = rng.normal(size=(8, 24))
        self.Y /= np.linalg.norm(self.Y, axis=1, keepdims=True)

    def test_cka_rotation_and_scaling_invariance(self):
        q, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(16, 16)))
        rotated = self.X @ q
        scaled = self.X * 5.0
        self.assertAlmostEqual(centered_linear_cka(self.X, self.X), 1.0, places=10)
        self.assertAlmostEqual(centered_linear_cka(self.X, rotated), 1.0, places=10)
        self.assertAlmostEqual(centered_linear_cka(self.X, scaled), 1.0, places=10)
        val = centered_linear_cka(self.X, self.Y)
        self.assertIsNotNone(val)
        self.assertTrue(0.0 <= val <= 1.0)
        self.assertAlmostEqual(val, centered_linear_cka(self.Y, self.X), places=10)

    def test_cka_zero_variance_returns_none(self):
        const = np.tile(np.array([[1.0, 0.0, 0.0]]), (5, 1))
        self.assertIsNone(centered_linear_cka(const, const))

    def test_mst_h0_order_and_rotation_invariance(self):
        perm = np.array([3, 0, 7, 2, 5, 1, 6, 4])
        q, _ = np.linalg.qr(np.random.default_rng(13).normal(size=(16, 16)))
        base_cos = mst_h0_total_length(self.X, metric="cosine")
        perm_cos = mst_h0_total_length(self.X[perm], metric="cosine")
        rot_cos = mst_h0_total_length(self.X @ q, metric="cosine")
        self.assertAlmostEqual(base_cos, perm_cos, places=10)
        self.assertAlmostEqual(base_cos, rot_cos, places=10)

        # Hand-calculated orthonormal basis: 4 points at pairwise cosine distance 1.0 -> MST = 3.0
        eye4 = np.eye(4)
        self.assertAlmostEqual(mst_h0_total_length(eye4, metric="cosine"), 3.0, places=10)
        self.assertAlmostEqual(mst_h0_total_length(eye4, metric="euclidean"), 3.0 * np.sqrt(2.0), places=10)

    def test_progression_ratio_and_recurrence(self):
        # Monotonic arc on S^1 -> high progression ratio
        angles = np.linspace(0.0, np.pi / 2, 6)
        arc = np.column_stack([np.cos(angles), np.sin(angles)])
        pr_arc = progression_ratio(arc)
        self.assertGreater(pr_arc, 0.85)
        self.assertLessEqual(pr_arc, 1.0)

        # Closed loop returning to start -> progression ratio == 0
        loop = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 0.0]])
        self.assertAlmostEqual(progression_ratio(loop), 0.0, places=10)
        self.assertGreater(recurrence_rate(loop, threshold=0.05), 0.0)
        self.assertIsNone(recurrence_rate(np.array([[1.0, 0.0], [0.0, 1.0]])))

    def test_corpus_spherical_gaussian_null_prevents_rank_collapse(self):
        # Simulate small-document high-dimensional regime: n=6 sentences in d=64, corpus N=400 >> d
        rng = np.random.default_rng(99)
        corpus = rng.normal(size=(400, 64))
        corpus /= np.linalg.norm(corpus, axis=1, keepdims=True)
        model = fit_corpus_spherical_gaussian(corpus, shrinkage=0.05)
        self.assertEqual(model["dimension"], 64)
        self.assertEqual(model["n_samples"], 400)

        doc = corpus[:6]
        res = matched_null_zscores(doc, corpus_null_model=model, n_draws=40, seed=20261204)
        self.assertEqual(res["cloud_null_type"], "corpus_spherical_projected_gaussian")
        self.assertEqual(res["trajectory_null_type"], "within_document_frozen_permutation")
        # Real doc drawn from the exact same isotropic corpus must NOT have huge spurious Z-score
        eff_z = res["cloud"]["centered_effective_rank"]["z"]
        self.assertIsNotNone(eff_z)
        self.assertLess(abs(eff_z), 3.5)
        # Null effective rank should stay near ~5.0 (not collapsed to ~3.0 like per-doc rank-(n-1) bug)
        self.assertGreater(res["cloud"]["centered_effective_rank"]["null_mean"], 4.4)

    def test_matched_null_zscores_ordered_trajectory_detects_smooth_path(self):
        # Smooth progression in 16D should have negative lag-1 Z-score vs frozen permutations
        angles = np.linspace(0.0, np.pi * 0.8, 10)
        smooth = np.zeros((10, 16))
        smooth[:, 0] = np.cos(angles)
        smooth[:, 1] = np.sin(angles)
        res = matched_null_zscores(smooth, corpus_null_model=None, n_draws=80, seed=20261204)
        self.assertLess(res["trajectory"]["lag1_cosine_mean"]["z"], -2.0)
        self.assertIsNone(res["cloud"]["pairwise_cosine_mean"]["z"])

    def test_cross_fitted_procrustes_residual_recovers_rotation(self):
        rng = np.random.default_rng(123)
        x_tr = rng.normal(size=(80, 12))
        x_te = rng.normal(size=(20, 12))
        q, _ = np.linalg.qr(rng.normal(size=(12, 12)))
        y_tr = x_tr @ q
        y_te = x_te @ q
        res = cross_fitted_procrustes_residual(x_tr, y_tr, x_te, y_te, ridge=1e-4)
        self.assertGreater(res["mean_cosine_alignment"], 0.999)
        self.assertLess(res["mean_l2_residual"], 0.05)

    def test_cross_fitted_procrustes_dual_mode_n_lt_d(self):
        rng = np.random.default_rng(456)
        x_tr = rng.normal(size=(12, 48))
        y_tr = rng.normal(size=(12, 32))
        x_te = rng.normal(size=(6, 48))
        y_te = rng.normal(size=(6, 32))
        res = cross_fitted_procrustes_residual(x_tr, y_tr, x_te, y_te, ridge=1e-1)
        self.assertEqual(res["n_train"], 12)
        self.assertEqual(res["n_test"], 6)
        self.assertTrue(-1.0 <= res["mean_cosine_alignment"] <= 1.0)


class Phase2EvaluationTests(unittest.TestCase):
    def test_holm_bonferroni_monotonicity(self):
        res = holm_bonferroni([0.001, 0.04, 0.02, 0.50], alpha=0.05)
        self.assertEqual(res["adjusted_p_values"][0], 0.004)
        self.assertAlmostEqual(res["adjusted_p_values"][2], 0.06, places=10)
        self.assertAlmostEqual(res["adjusted_p_values"][1], 0.08, places=10)
        self.assertEqual(res["rejected"], [True, False, False, False])

    def test_krippendorff_alpha_interval_and_nominal(self):
        perfect = [[1, 2, 3, 4, 5], [1, 2, 3, 4, 5]]
        self.assertAlmostEqual(krippendorff_alpha_interval(perfect, level="interval"), 1.0, places=10)
        self.assertAlmostEqual(krippendorff_alpha_interval(perfect, level="nominal"), 1.0, places=10)

        with_missing = [[1, 2, None, 4, 5], [1, 2, 3, 4, 5], [1, None, 3, 4, 5]]
        self.assertAlmostEqual(krippendorff_alpha_interval(with_missing, level="interval"), 1.0, places=10)

        disagree = [[1, 5, 1, 5], [5, 1, 5, 1]]
        self.assertLess(krippendorff_alpha_interval(disagree, level="interval"), 0.0)

    def test_gwet_ac1_handles_prevalence_paradox(self):
        # 96% agreement on skewed binary rubric (96 ones, 2 zeros, 2 disagreements)
        r1 = [1] * 98 + [0, 0]
        r2 = [1] * 96 + [0, 0, 1, 0]
        ac1 = gwet_ac1([r1, r2])
        self.assertGreater(ac1["raw_agreement"], 0.95)
        self.assertGreater(ac1["ac1"], 0.90)

    def test_per_class_fnr_at_fpr_excludes_exact_copies(self):
        # 20 non-identical dev positives scored [0.60..0.79], plus 10 exact copies scored 1.0
        dev_noncopy = np.linspace(0.60, 0.79, 20)
        dev_exact = np.ones(10)
        dev_neg = np.linspace(0.10, 0.55, 20)
        dev_scores = np.concatenate([dev_noncopy, dev_exact, dev_neg])
        dev_labels = np.array([1] * 30 + [0] * 20)
        dev_is_exact = np.array([False] * 20 + [True] * 10 + [False] * 20)

        # Test: 10 positives (0.70..0.90), 5 easy corruptions (0.20), 5 hard corruptions (0.85)
        test_scores = np.concatenate([np.linspace(0.70, 0.90, 10), np.full(5, 0.20), np.full(5, 0.85)])
        test_labels = np.array([1] * 10 + [0] * 10)
        test_classes = ["positive"] * 10 + ["negation_flip"] * 5 + ["certainty_inflation"] * 5

        res = per_class_fnr_at_fpr(
            dev_scores, dev_labels, test_scores, test_labels, test_classes,
            target_fpr=0.05, dev_is_exact_copy=dev_is_exact,
        )
        self.assertEqual(res["dev_noncopy_positives"], 20)
        self.assertEqual(res["dev_exact_copy_sanity_fpr"], 0.0)
        self.assertAlmostEqual(res["threshold"], 0.60, places=5)
        self.assertEqual(res["per_class"]["negation_flip"]["gate_status"], "machine-gated")
        self.assertEqual(res["per_class"]["certainty_inflation"]["gate_status"], "diagnostic-only")
        self.assertAlmostEqual(res["per_class"]["certainty_inflation"]["fnr_at_threshold"], 1.0)

    def test_joint_qualified_yield_preserves_all_attempt_denominator(self):
        rows = [
            {"output_support": 1, "required_source_coverage": 1.0, "modality_preservation": 1, "overlap_5gram": 0.12, "prose_naturalness": 4.2, "discourse_coherence": 4.0},
            {"abstained": True},
            {"output_support": 0, "required_source_coverage": 0.8, "modality_preservation": 1, "overlap_5gram": 0.10, "prose_naturalness": 4.0, "discourse_coherence": 4.0},
            {"output_support": 1, "required_source_coverage": 1.0, "modality_preservation": 1, "overlap_5gram": 0.65, "prose_naturalness": 4.5, "discourse_coherence": 4.5},
        ]
        res = joint_qualified_yield(rows)
        self.assertEqual(res["n_total"], 4)
        self.assertEqual(res["n_emitted"], 3)
        self.assertEqual(res["n_abstained"], 1)
        self.assertAlmostEqual(res["joint_qualified_yield"], 0.25)
        self.assertAlmostEqual(res["safe_abstention_rate"], 0.25)
        self.assertAlmostEqual(res["emitted_critical_error_rate"], 1.0 / 3.0)

    def test_paired_family_bootstrap_pvalue_detects_effect(self):
        rows = [{"id": f"r{i}", "source_family": f"f{i}", "baseline": 0.1, "candidate": 0.9} for i in range(20)]
        res = paired_family_bootstrap_pvalue(rows, seed=20261204, draws=1000)
        self.assertAlmostEqual(res["mean_difference"], 0.8, places=6)
        self.assertLess(res["two_sided_p_value"], 0.01)


class Phase2AblationTests(unittest.TestCase):
    def _sample_row(self):
        return {
            "family_id": "fam-001",
            "genre": "biomedical_abstract",
            "source": "Researchers reported that 12 patients improved by 4 percentage points and suggested the regimen may reduce symptoms without adverse events.",
            "claims": [
                {
                    "id": "c1",
                    "slots": {
                        "subject": "12 patients",
                        "relation": "improved by",
                        "object": "4 percentage points",
                        "polarity": "affirmed",
                        "modality": "reported",
                        "attribution": "researchers",
                        "conditions": "none stated",
                    },
                    "source_span": [0, 68],
                    "source_quote": "Researchers reported that 12 patients improved by 4 percentage points",
                },
                {
                    "id": "c2",
                    "slots": {
                        "subject": "the regimen",
                        "relation": "may reduce",
                        "object": "symptoms",
                        "polarity": "affirmed",
                        "modality": "hedged (may / suggested)",
                        "attribution": "researchers",
                        "conditions": "without adverse events",
                    },
                    "source_span": [73, 138],
                    "source_quote": "suggested the regimen may reduce symptoms without adverse events.",
                },
            ],
            "original_order": ["c1", "c2"],
            "alternative_order": ["c2", "c1"],
            "neutral_distractor_genre": "biomedical_abstract",
            "neutral_distractor": "Cardiology clinics in Toronto measured 88 echocardiograms using Doppler ultrasound to calibrate valve stiffness indices.",
        }

    def test_six_arm_prompt_compilation_and_a5_genre_guard(self):
        row = self._sample_row()
        self.assertEqual(len(PHASE2_ARMS), 6)
        for arm in PHASE2_ARMS:
            p = build_phase2_prompt(row, arm)
            self.assertIsInstance(p, str)
            if arm in ("A3_obscured_original", "A4_obscured_alternative"):
                self.assertNotIn("ORIGINAL PROSE", p)
                self.assertNotIn("source_quote", p)
            if arm == "A5_obscured_length_matched":
                self.assertIn("IRRELEVANT BACKGROUND REFERENCE", p)
                self.assertIn("Doppler ultrasound", p)

        bad_genre = dict(row, neutral_distractor_genre="news_journalism")
        with self.assertRaises(ValueError):
            build_phase2_prompt(bad_genre, "A5_obscured_length_matched")

    def test_distractor_intrusion_metric(self):
        row = self._sample_row()
        clean = "The study authors noted the therapy might ease symptoms with no adverse events among 12 patients."
        leaked = "The study authors noted Doppler ultrasound valve stiffness indices in 12 patients using echocardiograms."
        res_clean = distractor_intrusion_rate(row["neutral_distractor"], clean, row["source"])
        res_leaked = distractor_intrusion_rate(row["neutral_distractor"], leaked, row["source"])
        self.assertFalse(res_clean["has_intrusion"])
        self.assertTrue(res_leaked["has_intrusion"])
        self.assertGreater(res_leaked["leaked_salient_count"], 2)

    def test_deterministic_fact_audit_catches_unit_negation_and_certainty_drift(self):
        src = "Officials said the treatment may reduce pain by 4 percentage points without side effects."
        good = "According to officials, the treatment might lower pain by 4 percentage points without side effects."
        bad = "The treatment proved it lowers pain by 4 percent with side effects."
        a_good = deterministic_fact_audit(src, good)
        a_bad = deterministic_fact_audit(src, bad)
        self.assertGreater(a_good["deterministic_score"], a_bad["deterministic_score"])
        self.assertTrue(a_bad["pp_to_percent_drift"])
        self.assertTrue(a_bad["negation_mismatch"])
        self.assertTrue(a_bad["certainty_inflation_cue"])
        self.assertTrue(a_bad["attribution_drop_cue"])

    def test_ngram_overlap_and_kendall_tau(self):
        s = "one two three four five six seven eight"
        self.assertAlmostEqual(ngram_overlap_rate(s, s, n=5), 1.0)
        self.assertEqual(len(copied_ngrams(s, s, n=8)), 1)
        self.assertAlmostEqual(word_sequence_similarity(s, s), 1.0)
        self.assertAlmostEqual(kendall_tau_order(["c1", "c2", "c3", "c4"], ["c1", "c2", "c3", "c4"]), 1.0)
        self.assertAlmostEqual(kendall_tau_order(["c1", "c2", "c3", "c4"], ["c4", "c3", "c2", "c1"]), -1.0)


if __name__ == "__main__":
    unittest.main()
