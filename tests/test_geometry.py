import copy
import unittest
import numpy as np
from redraft_geometry_lab import analyze, centered_linear_cka, compare_spaces, EmbeddingRecord, ValidationError
from helpers import record

class GeometryTests(unittest.TestCase):
    def test_order_ablation(self):
        a = record(); b = copy.deepcopy(a)
        b["vectors"] = [a["vectors"][i] for i in [0, 3, 1, 4, 2]]
        x, y = analyze(a), analyze(b)
        self.assertAlmostEqual(x["cloud"]["pairwise_cosine_distance"]["mean"], y["cloud"]["pairwise_cosine_distance"]["mean"])
        self.assertAlmostEqual(x["cloud"]["centered_effective_rank"], y["cloud"]["centered_effective_rank"])
        self.assertNotAlmostEqual(x["trajectory"]["lag_cosine_distance"]["1"]["mean"], y["trajectory"]["lag_cosine_distance"]["1"]["mean"])

    def test_orthogonal_rotation(self):
        a = record(); b = copy.deepcopy(a)
        q, _ = np.linalg.qr(np.random.default_rng(42).normal(size=(3,3)))
        b["vectors"] = (np.array(a["vectors"]) @ q).tolist()
        result = compare_spaces(a,b)
        self.assertAlmostEqual(result["distance_pearson"], 1)
        self.assertAlmostEqual(result["distance_mean_absolute_difference"], 0)
        self.assertAlmostEqual(analyze(a)["trajectory"]["turn_radians"]["mean"], analyze(b)["trajectory"]["turn_radians"]["mean"])

    def test_cross_dimension(self):
        a = record(); b = copy.deepcopy(a)
        b["vectors"] = [row + [0,0] for row in a["vectors"]]
        b["provenance"]["encoder"] = "synthetic-other-encoder"
        self.assertEqual(compare_spaces(a,b)["right_dimension"], 5)
        self.assertAlmostEqual(compare_spaces(a,b)["distance_pearson"], 1)


    def test_nearby_nonconstant_distances_have_pearson_correlation(self):
        def angular_record(angles):
            return record(np.column_stack([np.cos(angles), np.sin(angles)]).tolist())

        def distances(data):
            vectors = EmbeddingRecord.from_dict(data).vectors
            return (1.0 - vectors @ vectors.T)[np.triu_indices(len(vectors), 1)]

        for scale in (1e-4, 3e-4, 1e-3, 1e-2):
            with self.subTest(scale=scale):
                a = angular_record(scale * np.array([0.0, 1.0, 4.0, 9.0]))
                b = angular_record(scale * np.array([0.0, 2.0, 3.0, 8.0]))
                x, y = distances(a), distances(b)
                self.assertGreater(np.ptp(x), 0)
                self.assertGreater(np.ptp(y), 0)
                same = compare_spaces(a, a)
                self.assertIsNotNone(same["distance_pearson"])
                self.assertAlmostEqual(same["distance_pearson"], 1.0)
                self.assertIsNone(same["undefined_reason"])
                expected = float(np.corrcoef(x, y)[0, 1])
                self.assertLess(expected, 0.99)
                self.assertAlmostEqual(compare_spaces(a, b)["distance_pearson"], expected)
                self.assertAlmostEqual(compare_spaces(b, a)["distance_pearson"], expected)

        constant = record(np.eye(4).tolist())
        small = angular_record(1e-4 * np.array([0.0, 1.0, 4.0, 9.0]))
        self.assertIsNone(compare_spaces(constant, small)["distance_pearson"])
        self.assertIsNone(compare_spaces(small, constant)["distance_pearson"])

    def test_positive_row_scaling(self):
        a = record(); b = copy.deepcopy(a)
        b["vectors"] = (np.array(a["vectors"]) * np.arange(1,6)[:,None]).tolist()
        self.assertAlmostEqual(compare_spaces(a,b)["distance_pearson"], 1)

    def test_large_finite(self):
        self.assertTrue(np.isfinite(EmbeddingRecord.from_dict(record([[1e308,1e308], [1e308,-1e308]])).vectors).all())

    def test_duplicates_defined_without_fake_turns(self):
        r = analyze(record([[1,0], [1,0], [1,0]]))
        self.assertEqual(r["trajectory"]["degenerate_steps"], 2)
        self.assertIsNone(r["trajectory"]["turn_radians"]["mean"])
        self.assertEqual(r["cloud"]["centered_effective_rank"], 0)
        self.assertIsNone(compare_spaces(record([[1,0]]*3), record([[1,0]]*3))["distance_pearson"])

    def test_near_constant_cka_remains_defined_when_centered_energy_is_nonzero(self):
        # The perturbation is intentionally tiny enough to exercise the old
        # absolute 1e-24 cutoff, while still representable in float64.
        epsilon = 1e-8
        left = np.ones((6, 3), dtype=np.float64)
        right = np.ones((6, 3), dtype=np.float64)
        left[:, 1] += epsilon * np.arange(6)
        right[:, 2] += epsilon * np.array([0, 1, 4, 9, 16, 25])
        value = centered_linear_cka(left, right)
        self.assertIsNotNone(value)
        self.assertAlmostEqual(value, np.corrcoef(np.arange(6), np.arange(6)**2)[0, 1]**2)
        self.assertAlmostEqual(centered_linear_cka(right, left), value)
        tiny = [[1, 0], [1, 1e-150], [1, -1e-150]]
        self.assertAlmostEqual(centered_linear_cka(tiny, tiny), 1.0)

    def test_exactly_constant_cka_is_undefined(self):
        for n in (3, 6, 17):
            constant = np.tile([1., 2., 3.], (n, 1))
            varied = np.eye(n)
            self.assertIsNone(centered_linear_cka(constant, varied))
            self.assertIsNone(centered_linear_cka(varied, constant))
            self.assertIsNone(centered_linear_cka(constant, constant))

    def test_two_units(self):
        r = analyze(record([[1,0], [0,1]]))
        self.assertIsNone(r["trajectory"]["turn_radians"]["mean"])
        self.assertIsNone(r["trajectory"]["lag_cosine_distance"]["3"]["mean"])
        self.assertIsNone(compare_spaces(record([[1,0], [0,1]]), record([[1,0], [0,1]]))["distance_pearson"])

    def test_invalid_records(self):
        mutations = [lambda d: d.update(vectors=[[0,0]]*5), lambda d: d["vectors"][0].__setitem__(0,float("nan")), lambda d: d["vectors"][0].__setitem__(0,float("inf")), lambda d: d["vectors"][0].__setitem__(0,True), lambda d: d["vectors"].pop(), lambda d: d["sentences"][1].update(id="s0"), lambda d: d["sentences"][1].update(start=11), lambda d: d["coverage"].update(truncated=True), lambda d: d["coverage"].update(covered_tokens=4), lambda d: d["provenance"].update(revision="main"), lambda d: d.update(text_sha256="bad")]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                d=record(); mutate(d)
                with self.assertRaises(ValidationError): EmbeddingRecord.from_dict(d)
        with self.assertRaises(ValidationError): EmbeddingRecord.from_dict(record([[1,0]]))

    def test_alignment_rejections(self):
        for key in ["document_id", "source_family", "text_sha256"]:
            b=record(); b[key]="b"*64
            with self.assertRaises(ValidationError): compare_spaces(record(),b)
        b=record(); b["sentences"][0]["sha256"]="b"*64
        with self.assertRaises(ValidationError): compare_spaces(record(),b)
        b=record(); b["provenance"]["segmentation_revision"]="other"
        with self.assertRaises(ValidationError): compare_spaces(record(),b)

    def test_hand_calculated_square(self):
        r=analyze(record([[1,0],[0,1],[-1,0],[0,-1]]))
        self.assertAlmostEqual(r["cloud"]["centered_effective_rank"],2)
        self.assertAlmostEqual(r["cloud"]["centered_stable_rank"],2)
        self.assertAlmostEqual(r["trajectory"]["turn_radians"]["mean"],np.pi/2)

    def test_direct_instance_tampering_rejected(self):
        import dataclasses
        r=EmbeddingRecord.from_dict(record())
        bad=dataclasses.replace(r,vectors=np.array([[1.,0.],[0.,1.]]))
        with self.assertRaises(ValidationError): analyze(bad)
        bad=dataclasses.replace(r,provenance=dict(r.provenance,private_draft="canary"))
        with self.assertRaises(ValidationError): analyze(bad)

    def test_adversarial_overflow_and_metadata(self):
        r=record();r["vectors"][0][0]=10**400
        with self.assertRaises(ValidationError): analyze(r)
        r=record();r["provenance"]["private_draft"]="canary"
        with self.assertRaises(ValidationError): analyze(r)

    def test_malformed_direct_metadata(self):
        import dataclasses
        r=EmbeddingRecord.from_dict(record())
        for values in [dict(sentence_ids=None),dict(spans=((),)*5),dict(vectors=np.ones((1025,3)))]:
            with self.assertRaises(ValidationError): analyze(dataclasses.replace(r,**values))
