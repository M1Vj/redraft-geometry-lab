import copy
from fractions import Fraction
from itertools import permutations
import math

import numpy as np
import unittest
import warnings
from redraft_geometry_lab import family_split, paired_family_bootstrap, paired_family_bootstrap_pvalue, ValidationError
from redraft_geometry_lab.plans import validate_plan, preservation_prompt
from helpers import plan

class EvaluationTests(unittest.TestCase):
    def test_family_split_no_leakage(self):
        rows=[{"id":f"{i}-{j}","source_family":f"family-{i}"} for i in range(100) for j in range(3)]
        a=family_split(rows); b=family_split(rows[::-1])
        self.assertEqual({k:set(v) for k,v in a["assignments"].items()}, {k:set(v) for k,v in b["assignments"].items()})
        locations={identifier:k for k,v in a["assignments"].items() for identifier in v}
        for i in range(100): self.assertEqual(len({locations[f"{i}-{j}"] for j in range(3)}),1)
        self.assertEqual(len(locations),300)

    def test_split_refuses_bad_input(self):
        for rows in [[{"id":"x","source_family":"a"}]*2, [{"id":"x","source_family":""}]]:
            with self.assertRaises(ValidationError): family_split(rows)
        with self.assertRaises(ValidationError): family_split([],fractions=(.5,.5,.5))
        with self.assertRaises(ValidationError): family_split([],fractions=(True,0,0))

    def test_bootstrap_equal_family_not_rows(self):
        rows=[{"id":str(i),"source_family":"a","baseline":0,"candidate":1} for i in range(10)]
        rows.append({"id":"b","source_family":"b","baseline":0,"candidate":-1})
        a=paired_family_bootstrap(rows,draws=100,seed=7)
        self.assertEqual(a["mean_difference"],0)
        self.assertEqual(a,paired_family_bootstrap(rows[::-1],draws=100,seed=7))
        self.assertEqual(a["percentile_interval"],[-1,1])

    def test_bootstrap_constant_difference(self):
        rows=[{"id":str(i),"source_family":str(i),"baseline":2,"candidate":3} for i in range(4)]
        a=paired_family_bootstrap(rows,draws=100)
        self.assertEqual(a["percentile_interval"],[1,1])

    def test_bootstrap_mixed_numeric_precision(self):
        # The float stores the boundary exactly, but the adjacent odd int
        # rounds to that float if converted before subtraction.
        for shift in range(53, 65):
            for sign in (-1, 1):
                for reverse in (False, True):
                    n = sign * (2**shift)
                    baseline, candidate = n + sign, float(n)
                    expected = -sign
                    if reverse:
                        baseline, candidate = candidate, baseline
                        expected = -expected
                    with self.subTest(n=n, reverse=reverse):
                        rows = [
                            dict(id=str(i), source_family=str(i),
                                 baseline=baseline, candidate=candidate)
                            for i in range(2)
                        ]
                        result = paired_family_bootstrap(rows, draws=100)
                        self.assertEqual(result["mean_difference"], expected)
                        self.assertEqual(result["percentile_interval"], [expected, expected])

    def test_bootstrap_preserves_small_residual_under_cancellation(self):
        for big, small in ((1.0, 2**-55), (1e308, 1e-100)):
            expected = float(Fraction(small) / 6)
            reference = None
            for order in permutations((big, small, -big)):
                with self.subTest(big=big, order=order):
                    rows = [dict(id=str(i), source_family="a", baseline=0,
                                 candidate=value) for i, value in enumerate(order)]
                    rows.append(dict(id="b", source_family="b", baseline=0, candidate=0))
                    result = paired_family_bootstrap(rows, draws=100, seed=7)
                    self.assertEqual(result["mean_difference"], expected)
                    self.assertGreater(result["percentile_interval"][1], expected)
                    if reference is None:
                        reference = result
                    self.assertEqual(result, reference)

    def test_bootstrap_keeps_precision_until_the_point_and_interval_are_returned(self):
        for scale in (2.0 ** -200, 1.0, 2.0 ** 200):
            for sign in (-1, 1):
                for sizes in ((2, 1), (2, 3, 1)):
                    grouped = [
                        [sign * scale, sign * math.nextafter(scale, math.inf)],
                        [-sign * scale] * sizes[1],
                    ]
                    if len(sizes) == 3:
                        grouped.append([0.0])
                    rows = [
                        dict(id=f"{family}-{i}", source_family=str(family),
                             baseline=0.0, candidate=value)
                        for family, values in enumerate(grouped)
                        for i, value in enumerate(values)
                    ]
                    means = [sum(map(Fraction, values)) / len(values) for values in grouped]
                    rng = np.random.default_rng(7)
                    draws = sorted(
                        sum(means[i] for i in rng.integers(len(means), size=len(means))) / len(means)
                        for _ in range(100)
                    )

                    def percentile(q):
                        index = q * (len(draws) - 1)
                        lo, hi = math.floor(index), math.ceil(index)
                        return float(draws[lo] + Fraction(index - lo) * (draws[hi] - draws[lo]))

                    expected = float(sum(means) / len(means))
                    for order in (rows, list(reversed(rows))):
                        with self.subTest(scale=scale, sign=sign, sizes=sizes, order=order[0]["id"]):
                            result = paired_family_bootstrap(order, seed=7, draws=100, confidence=.2)
                            self.assertEqual(result["mean_difference"], expected)
                            self.assertEqual(result["percentile_interval"], [percentile(.4), percentile(.6)])

    def test_bootstrap_overflow_risk_is_order_independent(self):
        values = (1e308, 1e308, -4.451828680704652e307)
        family_mean = float(sum(map(Fraction, values)) / len(values))
        expected = family_mean / 2
        results = []
        for order in set(permutations(values)):
            rows = [dict(id=str(i), source_family="a", baseline=0, candidate=v)
                    for i, v in enumerate(order)]
            rows.append(dict(id="zero", source_family="b", baseline=0, candidate=0))
            results.append(paired_family_bootstrap(rows, seed=7, draws=100))
        self.assertTrue(all(result["mean_difference"] == expected for result in results))
        self.assertTrue(all(result == results[0] for result in results))
        self.assertEqual(results[0]["percentile_interval"], [0.0, family_mean])

    def test_bootstrap_percentile_preserves_tiny_endpoint(self):
        rows = [dict(id=str(i), source_family=str(i), baseline=0, candidate=v)
                for i, v in enumerate((1e-100, 1e308))]
        result = paired_family_bootstrap(rows, seed=7, draws=100)
        self.assertEqual(result["percentile_interval"], [1e-100, 1e308])

    def test_bootstrap_pvalue_mixed_numeric_precision(self):
        big = 2**53
        rows = [
            dict(id=str(i), source_family=f"f{i}", baseline=float(big), candidate=big + 1)
            for i in range(6)
        ]
        res = paired_family_bootstrap_pvalue(rows, seed=0, draws=200)
        self.assertEqual(res["mean_difference"], 1.0)
        self.assertLess(res["two_sided_p_value"], 0.05)

    def test_bootstrap_pvalue_cancellation_order_invariant(self):
        base_f1 = [
            dict(id="1", source_family="f1", baseline=0.0, candidate=1e16),
            dict(id="2", source_family="f1", baseline=0.0, candidate=-1e16),
            dict(id="3", source_family="f1", baseline=0.0, candidate=1.0),
        ]
        rest = [
            dict(id="4", source_family="f2", baseline=0.0, candidate=1.0),
            dict(id="5", source_family="f3", baseline=0.0, candidate=1.0),
        ]
        ref = None
        for order in permutations(base_f1):
            res = paired_family_bootstrap_pvalue(list(order) + rest, seed=0, draws=200)
            self.assertAlmostEqual(res["mean_difference"], (1.0 / 3.0 + 2.0) / 3.0, places=12)
            if ref is None:
                ref = res
            self.assertEqual(res, ref)

    def test_bootstrap_pvalue_extreme_magnitude_no_overflow_warning(self):
        rows = [
            dict(id="1", source_family="f1", baseline=0.0, candidate=1e308),
            dict(id="2", source_family="f1", baseline=0.0, candidate=-1e308),
            dict(id="3", source_family="f1", baseline=0.0, candidate=1.0),
            dict(id="4", source_family="f2", baseline=0.0, candidate=1.0),
            dict(id="5", source_family="f3", baseline=0.0, candidate=1.0),
            dict(id="6", source_family="f4", baseline=0.0, candidate=1.0),
            dict(id="7", source_family="f5", baseline=0.0, candidate=1.0),
            dict(id="8", source_family="f6", baseline=0.0, candidate=1.0),
        ]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = paired_family_bootstrap_pvalue(rows, seed=0, draws=200)
        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(runtime_warns, [])
        self.assertAlmostEqual(res["mean_difference"], (1.0 / 3.0 + 5.0) / 6.0, places=12)
        self.assertLess(res["two_sided_p_value"], 0.05)

    def test_bootstrap_refusals(self):
        row={"id":"x","source_family":"a","baseline":0,"candidate":1}
        for rows in [[row], [row,row], [row,dict(row,id="y",source_family="b",candidate=float("inf"))], [row,dict(row,id="y",source_family="b",candidate=True)]]:
            with self.assertRaises(ValidationError): paired_family_bootstrap(rows,draws=100)
        with self.assertRaises(ValidationError): paired_family_bootstrap([],draws=99)
        with self.assertRaises(ValidationError): paired_family_bootstrap([],seed=True)

    def test_plan_and_prompt(self):
        p=plan(); result=validate_plan(p)
        self.assertTrue(result["valid_contract"]); self.assertFalse(result["execution_authorized"])
        prompt=preservation_prompt(p)
        for protected in ["may", "approximately", "2 percentage points", "negation", "complete source"]: self.assertIn(protected,prompt)

    def test_plan_refusals(self):
        mutations=[lambda p:p.update(geometry_role="optimize-human-score"),lambda p:p.update(detector_blind_review=False),lambda p:p["arms"][1].update(max_calls_per_family=2),lambda p:p["arms"][1].update(id="baseline"),lambda p:p["claims"].append(copy.deepcopy(p["claims"][0])),lambda p:p.update(review_requirements=["readability"]),lambda p:p["claims"][0].update(source_span=[2,1]),lambda p:p.update(rights_status="unknown"),lambda p:p["arms"][0].update(model_revision="main")]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                p=plan(); mutate(p)
                with self.assertRaises(ValidationError): validate_plan(p)

    def test_discourse_dependencies(self):
        p=plan()
        p["claims"].append(dict(p["claims"][0],id="c2",proposition="A later conclusion depends on c1."))
        p["discourse_order"]=["c1","c2"]; p["precedence_constraints"]=[["c1","c2"]]
        self.assertTrue(validate_plan(p)["valid_contract"])
        p["discourse_order"]=["c2","c1"]
        with self.assertRaises(ValidationError): validate_plan(p)
        p["discourse_order"]=["c1","c2"]; p["precedence_constraints"]=[["c1","c2"],["c2","c1"]]
        with self.assertRaises(ValidationError): validate_plan(p)

    def test_source_span_bound_and_required(self):
        p=plan(); p["source_length"]=10
        with self.assertRaises(ValidationError): validate_plan(p)
        p=plan(); p["claims"][0]["required"]=False
        with self.assertRaises(ValidationError): validate_plan(p)

    def test_malformed_review_list(self):
        p=plan();p["review_requirements"]=[{}]
        with self.assertRaises(ValidationError): validate_plan(p)

    def test_huge_numeric_input_refused(self):
        with self.assertRaises(ValidationError): family_split([],fractions=(10**400,.2,.2))
        with self.assertRaises(ValidationError): family_split([],fractions=None)
        with self.assertRaises(ValidationError): paired_family_bootstrap([{ "id":"a","source_family":"a","baseline":0,"candidate":10**400},{"id":"b","source_family":"b","baseline":0,"candidate":1}])
        with self.assertRaises(ValidationError): paired_family_bootstrap([{ "id":"a","source_family":"a","baseline":-10**308,"candidate":10**308},{"id":"b","source_family":"b","baseline":0,"candidate":1}])

