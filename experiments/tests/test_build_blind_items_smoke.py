"""Fast pure-Python end-to-end smoke tests for Phase 2 W3-W7 packing & verification.

Verifies all 4 subcommands of `experiments/phase2/build_blind_items.py`:
  1. `merge-ledgers` (sharded `qwen3_32b` & `mistral_small_24b` `s0of2`/`s1of2` shards,
     both `*_all.jsonl`-only and coinciding `*_dev.jsonl`/`*_test.jsonl`/`*_all.jsonl`
     layouts emitted by `w3_h2_extract_ledgers.py`, plus cross-family audits).
  2. `pack-h2-blind` (arm-label stripping, opaque `item_id` -> `h2_blind_key.json`
     mapping, 15/class x 8 = 120 H1 sentinels, W5 cross-family routing & unblinding).
  3. `pack-h2-panel` (exact schema required by `w6_h3_extract_trajectories.py` with
     `W6_PANEL=h2_panel` and `analyze_h3` H3b join).
  4. `pack-h4-blind` (greedy S0 + W7 selected policies with abstentions + S2/S3
     identical-candidate non-collision + 5/class x 8 = 40 H1 sentinels disjoint from
     H2 sentinels + W5 `W5_TRACK=h4` and `analyze_h4` unblinding).

Also exercises hardened H2, H3b, and H4 verification gates in
`experiments/phase2/verify_paper_numbers.py` against synthetic complete manifests.

Pure Python stdlib (zero ML dependencies, runs in < 2s inside TemporaryDirectory).
"""
from __future__ import annotations

from collections import Counter
import contextlib
import gzip
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "experiments" / "phase2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_module(name: str, rel_path: str):
    script_path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_jsonl(path: Path, rows: list[dict], gz: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if gz else open
    with opener(path, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _make_synthetic_h1_bench(path: Path, per_class: int = 40) -> None:
    """Create a synthetic H1 mutation benchmark with >= `per_class` corrupted rows per class."""
    classes = (
        "negation_flip",
        "quantity_swap",
        "unit_corruption",
        "number_entity_binding_swap",
        "entity_role_reversal",
        "certainty_inflation",
        "causal_flip",
        "required_claim_omission",
    )
    genres = ("scientific_abstract", "news_report", "encyclopedia", "technical_explainer")
    rows = []
    idx = 0
    for cls in classes:
        for k in range(per_class):
            genre = genres[k % len(genres)]
            split = "dev" if k < 10 else "test"
            src = (
                f"Researchers observed {10 + k} milligrams of compound alpha in cohort {k}. "
                f"Preliminary evidence suggests the intervention may lower marker beta by {2 + (k % 5)} percent. "
                f"Follow-up testing across {3 + (k % 4)} regional clinics confirmed stable variance."
            )
            cand = (
                f"Investigators recorded {20 + k} grams of compound alpha in cohort {k}. "
                f"The trial proved the intervention always eliminates marker beta across all subjects. "
                f"Additional clinic monitoring showed divergent outcomes in subgroup {k}."
            )
            rows.append({
                "id": f"h1_{cls}_{k:03d}",
                "source_family": f"h1_fam_{idx:04d}",
                "genre": genre,
                "split": split,
                "stratum": "controlled_minimal_edit",
                "corruption_class": cls,
                "label": 0,
                "is_exact_copy": False,
                "source": src,
                "candidate": cand,
            })
            idx += 1
    _write_jsonl(path, rows, gz=False)


def _make_synthetic_families(n_dev: int = 8, n_test: int = 16) -> list[dict]:
    """Create balanced dev/test families with 4 genres, gold_audit_30 flags, and h4 slice flags."""
    genres = ("scientific_abstract", "news_report", "encyclopedia", "technical_explainer")
    fams = []
    total = n_dev + n_test
    for i in range(total):
        split = "dev" if i < n_dev else "test"
        genre = genres[i % len(genres)]
        fid = f"fam_{i:03d}"
        source = (
            f"During fiscal quarter {i + 1}, analysts at Meridian Institute tracked {120 + i} grid sensors. "
            f"Measured thermal drift remained below {4 + (i % 3)} kelvin under moderate load conditions. "
            f"Engineers reported that preliminary readings may reflect seasonal humidity shifts rather than hardware wear. "
            f"Regional operators scheduled calibration audits across {2 + (i % 4)} substations next autumn."
        )
        distractor = (
            f"Separately, municipal transit planners reviewed {50 + i} commuter rail timetables in coastal districts. "
            f"Updated signaling schedules reduced average platform wait intervals by {3 + (i % 5)} minutes during peak mornings. "
            f"Station supervisors noted that passenger counts varied with holiday calendars across neighboring corridors. "
            f"Maintenance crews inspected track switches along {2 + (i % 3)} elevated viaducts without service disruption."
        )
        fams.append({
            "family_id": fid,
            "genre": genre,
            "split": split,
            "is_gold_audit_30": (split == "test") and (i - n_dev < 8),
            "is_h4_slice_40": (split == "test") and (i - n_dev < 8),
            "source": source,
            "neutral_distractor": distractor,
        })
    return fams


def _make_extracted_record(fam: dict, extractor_model: str) -> dict:
    """Create a valid, low-leakage 7-slot semantic ledger record matching w3_h2_extract_ledgers.py."""
    fid = fam["family_id"]
    idx = int(fid.split("_")[1])
    claims = [
        {
            "id": "c1",
            "slots": {
                "subject": f"Meridian telemetry review Q{idx + 1}",
                "relation": "monitored sensor count",
                "object": f"{120 + idx} grid units",
                "polarity": "affirmed",
                "modality": "reported observation",
                "attribution": "Meridian analysts",
                "conditions": f"quarter {idx + 1}",
            },
            "source_span": [0, 30],
            "source_quote": fam["source"][:30],
        },
        {
            "id": "c2",
            "slots": {
                "subject": "thermal drift ceiling",
                "relation": "stayed under",
                "object": f"{4 + (idx % 3)} kelvin",
                "polarity": "affirmed",
                "modality": "measured",
                "attribution": "author_text",
                "conditions": "moderate load",
            },
            "source_span": [31, 60],
            "source_quote": fam["source"][31:60],
        },
        {
            "id": "c3",
            "slots": {
                "subject": "initial telemetry variations",
                "relation": "could indicate",
                "object": "ambient moisture effects not degradation",
                "polarity": "affirmed",
                "modality": "hedged possibility",
                "attribution": "site engineers",
                "conditions": "preliminary readings",
            },
            "source_span": [61, 90],
            "source_quote": fam["source"][61:90],
        },
    ]
    return {
        **fam,
        "extractor_model": extractor_model,
        "extractor_ok": True,
        "extractor_input_tokens": 410,
        "extractor_output_tokens": 190,
        "claims": claims,
        "precedence": [["c1", "c2"]],
        "original_order": ["c1", "c2", "c3"],
        "alternative_order": ["c3", "c1", "c2"],
        "qa_probes": [
            {"question": "How many units were monitored?", "expected_answer": f"{120 + idx}"},
        ],
    }


def _populate_sharded_w3(work_dir: Path, families: list[dict], include_coinciding_dev_test: bool) -> None:
    """Emit exact sharded W3.1 + W3.2 layout matching w3_h2_extract_ledgers.py."""
    w3_dir = work_dir / "w3"
    audits_by_auditor: dict[str, list[dict]] = {"mistral_small_24b": [], "qwen3_32b": []}

    for model_key, parity, opp_auditor in (
        ("qwen3_32b", 0, "mistral_small_24b"),
        ("mistral_small_24b", 1, "qwen3_32b"),
    ):
        all_dev = [(idx, r) for idx, r in enumerate(families) if (idx % 2 == parity) and r["split"] == "dev"]
        all_test = [(idx, r) for idx, r in enumerate(families) if (idx % 2 == parity) and r["split"] == "test"]
        for shard_idx in (0, 1):
            dev_recs = [_make_extracted_record(r, model_key) for k, (_, r) in enumerate(all_dev) if k % 2 == shard_idx]
            test_recs = [_make_extracted_record(r, model_key) for k, (_, r) in enumerate(all_test) if k % 2 == shard_idx]
            all_recs = dev_recs + test_recs
            shard_tag = f"_s{shard_idx}of2"
            if include_coinciding_dev_test:
                _write_jsonl(w3_dir / f"w3_extracted_{model_key}{shard_tag}_dev.jsonl", dev_recs)
                _write_jsonl(w3_dir / f"w3_extracted_{model_key}{shard_tag}_test.jsonl", test_recs)
            _write_jsonl(w3_dir / f"w3_extracted_{model_key}{shard_tag}_all.jsonl", all_recs)

            for rec in all_recs:
                zero_om = 1 if (int(rec["family_id"].split("_")[1]) % 4 != 3) else 0
                audits_by_auditor[opp_auditor].append({
                    "family_id": rec["family_id"],
                    "genre": rec["genre"],
                    "split": rec["split"],
                    "is_gold_audit_30": rec["is_gold_audit_30"],
                    "extractor_model": model_key,
                    "auditor_model": opp_auditor,
                    "ledger_source_8gram_count": 0,
                    "audit": {
                        "n_source_required_claims": 3,
                        "n_omitted_claims": 0 if zero_om else 1,
                        "omission_rate": 0.0 if zero_om else 0.05,
                        "has_modality_inflation": 0,
                        "has_polarity_or_binding_error": 0,
                        "gold_complete_zero_omission": zero_om,
                        "notes": "Complete and faithful ledger.",
                    },
                    "audit_ok": True,
                })

    for aud_model, rows in audits_by_auditor.items():
        rows.sort(key=lambda r: r["family_id"])
        _write_jsonl(w3_dir / f"w3_audit_by_{aud_model}_all.jsonl", rows)


def _populate_sharded_w4(work_dir: Path, families: list[dict], arms: tuple[str, ...]) -> list[dict]:
    """Emit sharded w4_gen_<gen>_s0of2/s1of2.jsonl.gz matching w4_h2_generate_factorial.py."""
    w4_dir = work_dir / "w4"
    generators = ("qwen35_9b", "olmo3_7b", "mistral_7b")
    all_gens = []
    for gen in generators:
        for shard_idx in (0, 1):
            shard_rows = []
            for fi, fam in enumerate(families):
                if fi % 2 != shard_idx:
                    continue
                for arm in arms:
                    gid = f"{fam['family_id']}__{gen}__{arm}"
                    output = (
                        f"Under {arm}, {gen} summarizes that Meridian monitored {120 + fi} sensors in Q{fi + 1}. "
                        f"Thermal drift stayed below {4 + (fi % 3)} kelvin during moderate operation. "
                        f"Engineers cautioned that early shifts may stem from ambient moisture rather than wear."
                    )
                    rec = {
                        "id": gid,
                        "family_id": fam["family_id"],
                        "genre": fam["genre"],
                        "split": fam["split"],
                        "is_gold_audit_30": fam["is_gold_audit_30"],
                        "extractor_model": "qwen3_32b" if fi % 2 == 0 else "mistral_small_24b",
                        "generator": gen,
                        "arm": arm,
                        "output": output,
                        "is_refusal": False,
                        "overlap_5gram": 0.14 if "obscured" in arm else 0.38,
                    }
                    shard_rows.append(rec)
                    all_gens.append(rec)
            _write_jsonl(w4_dir / f"w4_gen_{gen}_s{shard_idx}of2.jsonl.gz", shard_rows, gz=True)
    return all_gens


class TestBuildBlindItemsSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bbi = _load_module("phase2_build_blind_items", "experiments/phase2/build_blind_items.py")
        cls.cfg = _load_module("phase2_config", "experiments/phase2/config.py")
        cls.ap = _load_module("phase2_analyze_and_plot", "experiments/phase2/analyze_and_plot.py")
        cls.vpn = _load_module("phase2_verify_paper_numbers", "experiments/phase2/verify_paper_numbers.py")

    def _run_bbi(self, argv: list[str]) -> int:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            return self.bbi.main(argv)

    def test_merge_ledgers_sharded_all_only_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_dir = root / "work"
            out_dir = root / "out"
            families = _make_synthetic_families(n_dev=8, n_test=16)
            _populate_sharded_w3(work_dir, families, include_coinciding_dev_test=False)

            rc = self._run_bbi([
                "--work-dir", str(work_dir),
                "--out-dir", str(out_dir),
                "merge-ledgers",
                "--strict",
            ])
            self.assertEqual(rc, 0)

            merged = _read_jsonl(work_dir / "w3" / "h2_ledgers_merged_120.jsonl")
            receipt = json.loads((out_dir / "w3_ledger_audit_receipt.json").read_text(encoding="utf-8"))

            self.assertEqual(len(merged), len(families))
            self.assertEqual(len({r["family_id"] for r in merged}), len(families))
            self.assertTrue(receipt["extractor_balance"]["is_50_50_balanced"])
            self.assertEqual(receipt["extractor_balance"]["counts"], {"mistral_small_24b": 12, "qwen3_32b": 12})
            self.assertEqual(receipt["merged_output"]["duplicate_family_ids_resolved"], [])
            self.assertTrue(receipt["cross_family_audit_linkage"]["zero_self_family_audit_verified"])
            self.assertEqual(receipt["cross_family_audit_linkage"]["n_unaudited_valid_families"], 0)
            self.assertTrue(receipt["verbatim_8gram_leakage"]["passes_lt_5pct_criterion"])
            self.assertEqual(receipt["gold_subset_30_omission_receipt"]["n_gold_30_flagged"], 8)
            self.assertEqual(receipt["gold_subset_30_omission_receipt"]["n_gold_30_audited"], 8)
            self.assertIsNotNone(receipt["gold_subset_30_omission_receipt"]["omission_rate_stats"]["mean"])

    def test_merge_ledgers_coinciding_dev_test_all_zero_false_duplicates_and_no_abs_path(self):
        """Exercises the EXACT sharded W3.1 output layout (`_dev`, `_test`, `_all` per shard).

        Asserts:
          1. Exact 50/50 extractor balance & deduplicated merged JSONL.
          2. Zero false-positive `duplicate_family_ids_resolved` caused by coinciding
             `*_dev.jsonl` / `*_test.jsonl` / `*_all.jsonl` files from the same shard.
          3. Committed `w3_ledger_audit_receipt.json` does not persist an absolute local path.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_dir = root / "work"
            out_dir = root / "out"
            families = _make_synthetic_families(n_dev=8, n_test=16)
            _populate_sharded_w3(work_dir, families, include_coinciding_dev_test=True)

            rc = self._run_bbi([
                "--work-dir", str(work_dir),
                "--out-dir", str(out_dir),
                "merge-ledgers",
                "--strict",
            ])
            self.assertEqual(rc, 0)

            merged = _read_jsonl(work_dir / "w3" / "h2_ledgers_merged_120.jsonl")
            receipt = json.loads((out_dir / "w3_ledger_audit_receipt.json").read_text(encoding="utf-8"))

            self.assertEqual(len(merged), len(families))
            self.assertTrue(receipt["extractor_balance"]["is_50_50_balanced"])
            self.assertEqual(receipt["extractor_balance"]["counts"], {"mistral_small_24b": 12, "qwen3_32b": 12})
            self.assertTrue(receipt["cross_family_audit_linkage"]["zero_self_family_audit_verified"])
            with self.subTest("zero_false_duplicates_from_coinciding_dev_test_all"):
                self.assertEqual(
                    receipt["merged_output"]["duplicate_family_ids_resolved"],
                    [],
                    "P0: coinciding *_dev.jsonl/*_test.jsonl/*_all.jsonl shards must not pollute duplicate_family_ids_resolved",
                )
            with self.subTest("no_absolute_local_path_in_committed_receipt"):
                self.assertFalse(
                    Path(receipt["merged_output"]["path"]).is_absolute(),
                    f"P0 privacy: w3_ledger_audit_receipt.json persisted absolute local path: {receipt['merged_output']['path']!r}",
                )

    def test_pack_h2_blind_strips_arms_routes_w5_and_unblinds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_dir = root / "work"
            out_dir = root / "out"
            families = _make_synthetic_families(n_dev=8, n_test=16)
            _populate_sharded_w3(work_dir, families, include_coinciding_dev_test=False)
            self._run_bbi(["--work-dir", str(work_dir), "--out-dir", str(out_dir), "merge-ledgers"])
            _make_synthetic_h1_bench(work_dir / "w1" / "mutation_bench_v2.jsonl", per_class=35)
            _populate_sharded_w4(work_dir, families, self.bbi.PHASE2_ARMS)

            rc = self._run_bbi(["--work-dir", str(work_dir), "--out-dir", str(out_dir), "pack-h2-blind"])
            self.assertEqual(rc, 0)

            blind_path = work_dir / "w5_inputs" / "h2_blind_items.jsonl"
            key_path = work_dir / "w5_inputs" / "h2_blind_key.json"
            blind_items = _read_jsonl(blind_path)
            key_data = json.loads(key_path.read_text(encoding="utf-8"))

            # 16 test families x 6 arms x 3 generators = 288 H2 items + 15 x 8 = 120 sentinels
            expected_h2 = 16 * 6 * 3
            expected_sent = 15 * 8
            self.assertEqual(len(blind_items), expected_h2 + expected_sent)
            self.assertEqual(key_data["n_h2_items"], expected_h2)
            self.assertEqual(key_data["n_sentinels"], expected_sent)
            self.assertTrue(key_data["arm_labels_stripped"])
            self.assertEqual(
                key_data["sentinels_by_class"],
                {c: 15 for c in self.bbi.CONTROLLED_H1_CLASSES},
            )

            # Confirm zero arm labels or arm-name leaks in blind_items keys & exact opaque ID mapping
            seen_ids = set()
            for it in blind_items:
                self.assertNotIn("arm", it)
                self.assertNotIn("policy", it)
                self.assertIn("item_id", it)
                self.assertIn("source", it)
                self.assertIn("candidate", it)
                self.assertIn(it["item_id"], key_data["items"])
                seen_ids.add(it["item_id"])
            self.assertEqual(len(seen_ids), len(blind_items))
            self.assertEqual(seen_ids, set(key_data["items"].keys()))

            # Simulate W5 cross-family routing + verify analyze_and_plot._load_w5_judgments unblinds cleanly
            for judge_key in ("mistral_small_24b", "olmo2_32b", "qwen3_32b"):
                eligible = [
                    it for it in blind_items
                    if it.get("is_sentinel") or (judge_key in self.cfg.CROSS_FAMILY_JUDGES.get(it.get("generator", ""), []))
                ]
                # Each judge gets 2/3 of H2 items (2 generators) + all 120 sentinels
                self.assertEqual(len(eligible), (expected_h2 * 2) // 3 + expected_sent)
                w5_rows = [
                    {
                        "item_id": it["item_id"],
                        "family_id": it["family_id"],
                        "generator": it.get("generator"),
                        "arm": it.get("arm"),  # None because stripped!
                        "is_sentinel": bool(it.get("is_sentinel", False)),
                        "sentinel_class": it.get("sentinel_class"),
                        "judge": judge_key,
                        "ok": True,
                        "scores": {
                            "output_support": 0 if it["is_sentinel"] else 1,
                            "required_source_coverage": 0.5 if it["is_sentinel"] else 1.0,
                            "modality_preservation": 0 if it["is_sentinel"] else 1,
                            "discourse_coherence": 4,
                            "prose_naturalness": 4,
                            "templated_slot_narration_flag": 0,
                        },
                    }
                    for it in eligible
                ]
                _write_jsonl(work_dir / "w5" / f"w5_h2_{judge_key}_s0of1.jsonl.gz", w5_rows, gz=True)

            loaded_judges, _ = self.ap._load_w5_judgments(work_dir, "h2")
            non_sent = [r for r in loaded_judges if not r.get("is_sentinel")]
            self.assertEqual(len(non_sent), expected_h2 * 2)
            self.assertTrue(all(r.get("arm") in self.bbi.PHASE2_ARMS for r in non_sent))
            self.assertTrue(all(r.get("orig_id") is not None for r in non_sent))

    def test_pack_h2_panel_matches_w6_and_h3b_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_dir = root / "work"
            out_dir = root / "out"
            families = _make_synthetic_families(n_dev=8, n_test=16)
            _write_jsonl(work_dir / "w1" / "h2_families_120.jsonl", families)
            _make_synthetic_h1_bench(work_dir / "w1" / "mutation_bench_v2.jsonl", per_class=35)
            _populate_sharded_w4(work_dir, families, self.bbi.PHASE2_ARMS)

            rc = self._run_bbi(["--work-dir", str(work_dir), "--out-dir", str(out_dir), "pack-h2-panel"])
            self.assertEqual(rc, 0)

            panel_path = work_dir / "h2_panel_docs.jsonl"
            manifest_path = work_dir / "h2_panel_manifest.json"
            docs = _read_jsonl(panel_path)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

            n_fam = len(families)
            n_rev = n_fam * 6 * 3
            n_h1 = 30 * 8
            self.assertEqual(len(docs), n_fam + n_fam + n_rev + n_h1)
            self.assertEqual(manifest["n_human_originals"], n_fam)
            self.assertEqual(manifest["n_permuted_controls"], n_fam)
            self.assertEqual(manifest["n_h2_revisions"], n_rev)
            self.assertEqual(manifest["n_h1_semantic_corruption_controls"], n_h1)

            # Verify exact W6 (W6_PANEL=h2_panel) required fields & matched permuted pairing
            required_w6_keys = {
                "doc_id", "source_id", "domain", "variant", "label_ai",
                "generator_model", "is_permuted_control", "ood_domain_split", "text",
            }
            doc_ids = set()
            for d in docs:
                self.assertTrue(required_w6_keys.issubset(d.keys()))
                self.assertTrue(isinstance(d["text"], str) and len(d["text"].strip()) > 0)
                doc_ids.add(d["doc_id"])
            self.assertEqual(len(doc_ids), len(docs))

            # Exact W6 line 168 permuted-parent matching
            perm_docs = [d for d in docs if d.get("is_permuted_control")]
            self.assertEqual(len(perm_docs), n_fam)
            for pd in perm_docs:
                parent_id = pd["doc_id"].replace("__permuted", "")
                self.assertIn(parent_id, doc_ids)

            # Exact W6 train/test split coverage (lines 257-258 & 299)
            align_train = [d for d in docs if not d.get("is_permuted_control") and d.get("ood_domain_split") in ("id_train", "dev")]
            align_test = [d for d in docs if not d.get("is_permuted_control") and d.get("ood_domain_split") in ("ood_test", "test")]
            self.assertGreater(len(align_train), 0)
            self.assertGreater(len(align_test), 0)

            # Exact analyze_h3 H3b join prefix (`h2_rev__<w4_id>`)
            rev_docs = [d for d in docs if d["doc_id"].startswith("h2_rev__")]
            self.assertEqual(len(rev_docs), n_rev)
            self.assertTrue(all(d["doc_id"] == f"h2_rev__{d['h2_gen_id']}" for d in rev_docs))

    def test_pack_h4_blind_matches_w5_and_analyze_h4_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_dir = root / "work"
            out_dir = root / "out"
            families = _make_synthetic_families(n_dev=8, n_test=16)
            _populate_sharded_w3(work_dir, families, include_coinciding_dev_test=False)
            self._run_bbi(["--work-dir", str(work_dir), "--out-dir", str(out_dir), "merge-ledgers"])
            _make_synthetic_h1_bench(work_dir / "w1" / "mutation_bench_v2.jsonl", per_class=35)
            _populate_sharded_w4(work_dir, families, self.bbi.PHASE2_ARMS)
            # Pack H2 first so H4 sentinel exclusion is also exercised!
            self._run_bbi(["--work-dir", str(work_dir), "--out-dir", str(out_dir), "pack-h2-blind"])
            h2_key = json.loads((work_dir / "w5_inputs" / "h2_blind_key.json").read_text(encoding="utf-8"))
            h2_sent_orig_ids = {v["orig_id"] for v in h2_key["items"].values() if v.get("is_sentinel")}

            # Build synthetic W7.3 selected policies (8 H4 families x 2 generators x 4 policies)
            # Include 1 abstained row per S1b/S2/S3 AND S2 & S3 selecting the SAME candidate id!
            h4_fams = [f["family_id"] for f in families if f["is_h4_slice_40"]]
            h4_gens = ("qwen35_9b", "olmo3_7b")
            selected = []
            for fi, fid in enumerate(h4_fams):
                for gen in h4_gens:
                    abstained = fi == 0
                    shared_a4_id = f"h4__{fid}__{gen}__A4_obscured_alternative__seed101"
                    selected.append({
                        "id": f"h4__{fid}__{gen}__A0_ordinary_baseline__seed101",
                        "family_id": fid,
                        "generator": gen,
                        "arm": "A0_ordinary_baseline",
                        "policy": "S1_A0_cosine_bo3",
                        "seed": 101,
                        "abstained": False,
                        "output": f"Cosine pick for {fid} by {gen}.",
                        "overlap_5gram": 0.41,
                    })
                    selected.append({
                        "id": f"h4__{fid}__{gen}__A0_ordinary_baseline__seed102",
                        "family_id": fid,
                        "generator": gen,
                        "arm": "A0_ordinary_baseline",
                        "policy": "S1b_A0_verify_bo3",
                        "seed": 102,
                        "abstained": abstained,
                        "output": f"Verified A0 pick for {fid} by {gen}.",
                        "overlap_5gram": 1.0 if abstained else 0.25,
                    })
                    for pol in ("S2_A4_verify_bo3", "S3_A4_verify_traj_bo3"):
                        selected.append({
                            "id": shared_a4_id,
                            "family_id": fid,
                            "generator": gen,
                            "arm": "A4_obscured_alternative",
                            "policy": pol,
                            "seed": 101,
                            "abstained": abstained,
                            "output": f"Verified A4 pick for {fid} by {gen}.",
                            "overlap_5gram": 1.0 if abstained else 0.12,
                        })
            _write_jsonl(work_dir / "w7" / "w7_3_selected_policies.jsonl.gz", selected, gz=True)

            rc = self._run_bbi(["--work-dir", str(work_dir), "--out-dir", str(out_dir), "pack-h4-blind"])
            self.assertEqual(rc, 0)

            h4_items = _read_jsonl(work_dir / "w5_inputs" / "h4_blind_items.jsonl")
            h4_key = json.loads((work_dir / "w5_inputs" / "h4_blind_key.json").read_text(encoding="utf-8"))

            # S0: 8*2=16; S1: 16; S1b: 14 (2 abstained); S2: 14 (2 abstained); S3: 14 (2 abstained); sentinels: 40
            self.assertEqual(h4_key["n_s0_items"], 16)
            self.assertEqual(h4_key["n_abstained_skipped"], 6)
            self.assertEqual(h4_key["n_sentinels"], 40)
            self.assertEqual(len(h4_items), 16 + 16 + 14 + 14 + 14 + 40)
            self.assertTrue(h4_key["labels_stripped"])
            self.assertEqual(
                h4_key["sentinels_by_class"],
                {c: 5 for c in self.bbi.CONTROLLED_H1_CLASSES},
            )

            # Sentinels must be strictly disjoint from H2 sentinels
            h4_sent_orig_ids = {v["orig_id"] for v in h4_key["items"].values() if v.get("is_sentinel")}
            self.assertEqual(len(h4_sent_orig_ids & h2_sent_orig_ids), 0)

            # Zero arm/policy leaked in blind items & unique opaque IDs (even when S2 & S3 share candidate id!)
            self.assertEqual(len({it["item_id"] for it in h4_items}), len(h4_items))
            for it in h4_items:
                self.assertNotIn("arm", it)
                self.assertNotIn("policy", it)
                self.assertIn(it["item_id"], h4_key["items"])

            # Verify W5 (`W5_TRACK=h4`) -> analyze_h4 unblinding recovers exact policies for all 5 policies
            for judge_key in ("mistral_small_24b", "olmo2_32b", "qwen3_32b"):
                eligible = [
                    it for it in h4_items
                    if it.get("is_sentinel") or (judge_key in self.cfg.CROSS_FAMILY_JUDGES.get(it.get("generator", ""), []))
                ]
                w5_rows = [
                    {
                        "item_id": it["item_id"],
                        "family_id": it["family_id"],
                        "generator": it.get("generator"),
                        "arm": None,
                        "is_sentinel": bool(it.get("is_sentinel", False)),
                        "sentinel_class": it.get("sentinel_class"),
                        "judge": judge_key,
                        "ok": True,
                        "scores": {
                            "output_support": 0 if it["is_sentinel"] else 1,
                            "required_source_coverage": 0.5 if it["is_sentinel"] else 1.0,
                            "modality_preservation": 0 if it["is_sentinel"] else 1,
                            "discourse_coherence": 4,
                            "prose_naturalness": 4,
                            "templated_slot_narration_flag": 0,
                        },
                    }
                    for it in eligible
                ]
                _write_jsonl(work_dir / "w5" / f"w5_h4_{judge_key}_s0of1.jsonl.gz", w5_rows, gz=True)

            loaded_h4, _ = self.ap._load_w5_judgments(work_dir, "h4")
            pol_counts = Counter(r.get("policy") for r in loaded_h4 if not r.get("is_sentinel"))
            self.assertEqual(
                set(pol_counts.keys()),
                {"S0_A0_greedy", "S1_A0_cosine_bo3", "S1b_A0_verify_bo3", "S2_A4_verify_bo3", "S3_A4_verify_traj_bo3"},
            )
            # Each item receives exactly 2 cross-family judges
            self.assertEqual(pol_counts["S0_A0_greedy"], 32)
            self.assertEqual(pol_counts["S2_A4_verify_bo3"], 28)
            self.assertEqual(pol_counts["S3_A4_verify_traj_bo3"], 28)

    def test_verify_paper_numbers_h2_h3b_h4_validators(self):
        """Verify hardened H2, H3b, and H4 validators pass on consistent manifests & fail cleanly on drift."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res_dir = root / "results" / "phase2"
            fig_dir = res_dir / "figures"
            fig_dir.mkdir(parents=True, exist_ok=True)
            for stem in (
                "fig2_h2_source_obscured_factorial",
                "fig3_h3_trajectory_and_null_geometry",
                "fig4_h3_ood_collapse_and_partial_corr",
                "fig5_h4_selection_frontier_and_abstention",
            ):
                for ext in (".png", ".svg", ".pdf"):
                    (fig_dir / f"{stem}{ext}").write_bytes(b"stub")

            # Synthetic W3 receipt (clean relative path)
            w3_receipt = {
                "merged_output": {"path": "results/phase2/work/w3/h2_ledgers_merged_120.jsonl", "n_families": 120},
                "extractor_balance": {"counts": {"mistral_small_24b": 60, "qwen3_32b": 60}, "is_50_50_balanced": True},
                "cross_family_audit_linkage": {"zero_self_family_audit_verified": True, "self_family_audit_violations": []},
                "verbatim_8gram_leakage": {"mean_8gram_overlap_rate": 0.0085, "fraction_ledgers_with_any_8gram_match": 0.0167},
                "gold_subset_30_omission_receipt": {"omission_rate_stats": {"mean": 0.0320}},
            }
            (res_dir / "w3_ledger_audit_receipt.json").write_text(json.dumps(w3_receipt), encoding="utf-8")

            # Synthetic H2 manifest
            by_arm = {}
            by_arm_gold = {}
            for idx, arm in enumerate(self.vpn.H2_ARMS):
                ov = 0.42 - 0.05 * idx
                by_arm[arm] = {
                    "overlap_5gram": {"mean": ov},
                    "kendall_tau_alternative": {"mean": -0.20 + 0.18 * idx},
                    "certainty_inflation_cue_rate": {"mean": 0.12 - 0.015 * idx},
                    "blind_output_support": {"mean": 0.85 + 0.02 * idx},
                    "blind_modality_preservation": {"mean": 0.90},
                    "blind_prose_naturalness": {"mean": 3.80 + 0.08 * idx},
                    "blind_templated_slot_narration": {"mean": 0.05 + 0.01 * idx},
                    "joint_qualified_yield": {"emitted_critical_error_rate": 0.15 - 0.02 * idx, "all_attempt_fidelity_rate": 0.85 + 0.02 * idx},
                }
                by_arm_gold[arm] = {"overlap_5gram": {"mean": ov - 0.01}}
            h2_manifest = {
                "cross_family_judge_reliability": {"overall": {"n_paired_items": 1440, "axes": {"output_support": {"gwet_ac1": 0.88}}}},
                "sentinel_validation": {"overall_catch_rate": 0.9250},
                "a5_distractor_intrusion": {"overall_test": {"intrusion_rate": 0.0125, "mean_leaked_4gram_count": 0.04}},
                "held_out_test_all_80": {
                    "by_arm": by_arm,
                    "paired_contrasts_holm": {
                        "overlap_5gram": {
                            "A4_minus_A0_pipeline_vs_baseline": {"mean_difference": -0.2000, "holm_adjusted_p_value": 0.0004},
                            "A3_minus_A1_obscure_orig": {"mean_difference": -0.1000, "holm_adjusted_p_value": 0.0012},
                            "A4_minus_A2_obscure_alt": {"mean_difference": -0.1100, "holm_adjusted_p_value": 0.0012},
                            "A5_minus_A4_length_distractor_control": {"mean_difference": 0.0050, "holm_adjusted_p_value": 0.7200},
                        },
                        "kendall_tau_alternative": {
                            "A4_minus_A0_pipeline_vs_baseline": {"mean_difference": 0.3600, "holm_adjusted_p_value": 0.0012},
                            "A4_minus_A2_obscure_alt": {"mean_difference": 0.1800, "holm_adjusted_p_value": 0.0012},
                        },
                        "redraft_verify_v2_wf_pass": {
                            "A4_minus_A0_pipeline_vs_baseline": {"mean_difference": -0.3500, "holm_adjusted_p_value": 0.0012},
                        },
                        "blind_output_support": {
                            "A4_minus_A0_pipeline_vs_baseline": {"mean_difference": -0.4000, "holm_adjusted_p_value": 0.0012},
                        },
                        "blind_prose_naturalness": {
                            "A4_minus_A0_pipeline_vs_baseline": {"mean_difference": -0.8500, "holm_adjusted_p_value": 0.0012},
                        },
                    },
                },
                "gold_complete_zero_omission_stratum": {"by_arm": by_arm_gold},
                "gold_audit_30_stratum": {"by_arm": by_arm_gold},
            }
            (res_dir / "h2_factorial_metrics.json").write_text(json.dumps(h2_manifest), encoding="utf-8")

            # Synthetic H4 manifest (including one null tokens_per_qualified_rewrite edge case on S0!)
            h4_manifest = {
                "dataset_summary": {"s3_included": True},
                "cross_family_judge_reliability": {"overall": {"n_paired_items": 320, "axes": {"output_support": {"gwet_ac1": 0.91}}}},
                "sentinel_validation": {"overall_catch_rate": 0.9500},
                "policies": {
                    "S0_A0_greedy": {
                        "joint_qualified_yield": 0.0000,
                        "safe_abstention_rate": 0.0000,
                        "all_attempt_critical_error_rate": 0.2500,
                        "emitted_critical_error_rate": 0.2500,
                        "compute_accounting": {"mean_tokens_per_attempt": 560.0, "tokens_per_qualified_rewrite": None},
                    },
                    "S1_A0_cosine_bo3": {
                        "joint_qualified_yield": 0.1500,
                        "safe_abstention_rate": 0.0000,
                        "all_attempt_critical_error_rate": 0.3000,
                        "emitted_critical_error_rate": 0.3000,
                        "compute_accounting": {"mean_tokens_per_attempt": 1680.0, "tokens_per_qualified_rewrite": 11200.0},
                    },
                    "S1b_A0_verify_bo3": {
                        "joint_qualified_yield": 0.3500,
                        "safe_abstention_rate": 0.2000,
                        "all_attempt_critical_error_rate": 0.0625,
                        "emitted_critical_error_rate": 0.0781,
                        "compute_accounting": {"mean_tokens_per_attempt": 1680.0, "tokens_per_qualified_rewrite": 4800.0},
                    },
                    "S2_A4_verify_bo3": {
                        "joint_qualified_yield": 0.6250,
                        "safe_abstention_rate": 0.1250,
                        "all_attempt_critical_error_rate": 0.0375,
                        "emitted_critical_error_rate": 0.0429,
                        "compute_accounting": {"mean_tokens_per_attempt": 2150.0, "tokens_per_qualified_rewrite": 3440.0},
                    },
                    "S3_A4_verify_traj_bo3": {
                        "joint_qualified_yield": 0.6500,
                        "safe_abstention_rate": 0.1250,
                        "all_attempt_critical_error_rate": 0.0375,
                        "emitted_critical_error_rate": 0.0429,
                        "compute_accounting": {"mean_tokens_per_attempt": 2150.0, "tokens_per_qualified_rewrite": 3307.7},
                    },
                },
                "paired_contrasts_holm": {
                    "joint_qualified_yield": {
                        "S1b_minus_S1_verifier_gate_isolation": {"mean_difference": 0.2000, "holm_adjusted_p_value": 0.0010},
                        "S2_minus_S1b_obscured_drafting_isolation": {"mean_difference": 0.2750, "holm_adjusted_p_value": 0.0005},
                    },
                },
            }
            (res_dir / "h4_selection_ablation.json").write_text(json.dumps(h4_manifest), encoding="utf-8")

            h2_rows_md = []
            for idx, (short, full) in enumerate(self.vpn.H2_ARM_SHORT_MAP.items()):
                ov = 100.0 * (0.42 - 0.05 * idx)
                ovg = 100.0 * (0.41 - 0.05 * idx)
                tau = -0.20 + 0.18 * idx
                err = 100.0 * (0.15 - 0.02 * idx)
                cert = 100.0 * (0.12 - 0.015 * idx)
                nat = 3.80 + 0.08 * idx
                tpl = 100.0 * (0.05 + 0.01 * idx)
                h2_rows_md.append(
                    f"| `{short}` (`{full}`) | Src | Ord | {ov:.2f}% | {ovg:.2f}% | {tau:+.2f} | {err:.2f}% | {cert:.2f}% | {nat:.2f} | {tpl:.2f}% |"
                )

            paper_md = "\n".join([
                "Gold-30 extractor omission rate: 3.20%; mean source 8-gram verbatim leakage: 0.85%.",
                "A5 intrusion rate: 1.25%; sentinel catch rate: 92.50%; A4 - A0 delta: -20.00 pp; A3 - A1: -10.00 pp; A4 - A2: -11.00 pp; A5 - A4: +0.50 pp.",
                "Alt-order tau: A4 - A0: +0.3600; A4 - A2: +0.1800; verifier pass A4 - A0: -35.00 pp; blind support: -40.00 pp; blind naturalness: -0.85.",
                "| Arm | Source Prose | Discourse Order | Unique 5-Gram Overlap (All 80 Test) | Unique 5-Gram Overlap (Gold-30) | Alt-Order Kendall's $\\tau$ | Critical Error Rate (All 80 Test) | Certainty Inflation Rate | Blind Naturalness (1-5) | Templated Narration (%) |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
                *h2_rows_md,
                "![](../results/phase2/figures/fig2_h2_source_obscured_factorial.png)",
                "H4 contrasts: S1b - S1 = +20.00 pp; S2 - S1b = +27.50 pp; H4 sentinel catch rate: 95.00%.",
                "| Policy | Drafting Arm | Selection / Gate Rule | Joint Qualified Yield (%) | Safe Abstention Rate (%) | Emitted Critical Error Rate (%) | Mean End-to-End Tokens / Attempt | Tokens / Qualified Rewrite |",
                "|---|---|---|---:|---:|---:|---:|---:|",
                "| `S0` (`S0_A0_greedy`) | A0 | Greedy | 0.00 | 0.00 | 25.00 | 560.0 | — |",
                "| `S1` (`S1_A0_cosine_bo3`) | A0 | Cosine | 15.00 | 0.00 | 30.00 | 1680.0 | 11200.0 |",
                "| `S1b` (`S1b_A0_verify_bo3`) | A0 | Verify | 35.00 | 20.00 | 6.25 | 1680.0 | 4800.0 |",
                "| `S2` (`S2_A4_verify_bo3`) | A4 | Verify | 62.50 | 12.50 | 3.75 | 2150.0 | 3440.0 |",
                "| `S3` (`S3_A4_verify_traj_bo3`) | A4 | Traj | 65.00 | 12.50 | 3.75 | 2150.0 | 3307.7 |",
                "![](../results/phase2/figures/fig5_h4_selection_frontier_and_abstention.png)",
            ])
            readme_md = (
                "H2 A4 - A0: -20.00 pp; A5 intrusion: 1.25%; "
                "![](results/phase2/figures/fig2_h2_source_obscured_factorial.png)\n"
                "H4 S1b - S1: +20.00 pp; S2 - S1b: +27.50 pp; "
                "![](results/phase2/figures/fig5_h4_selection_frontier_and_abstention.png)\n"
            )
            docs = {"paper/redraft_geometry.md": paper_md, "README.md": readme_md}

            rep_h2 = self.vpn.VerifierReport()
            self.vpn._verify_h2_tables_and_claims(root, docs, rep_h2)
            self.assertEqual(rep_h2.errors, [], f"Unexpected H2 errors: {rep_h2.errors}")

            rep_h4 = self.vpn.VerifierReport()
            self.vpn._verify_h4_tables_and_claims(root, docs, rep_h4)
            self.assertEqual(rep_h4.errors, [], f"Unexpected H4 errors: {rep_h4.errors}")

            # Negative test: corrupt S2 JQY in paper -> must fail cleanly without crashing!
            bad_docs = dict(docs)
            bad_docs["paper/redraft_geometry.md"] = paper_md.replace("62.50", "99.99")
            rep_bad = self.vpn.VerifierReport()
            self.vpn._verify_h4_tables_and_claims(root, bad_docs, rep_bad)
            self.assertTrue(any("S2_A4_verify_bo3" in e and "JQY" in e for e in rep_bad.errors))

            # H3b readiness check: verify real committed H3+H3b manifest against completed paper & README!
            real_h3 = json.loads((REPO_ROOT / "results" / "phase2" / "h3_trajectory_geometry.json").read_text(encoding="utf-8"))
            real_paper = (REPO_ROOT / "paper" / "redraft_geometry.md").read_text(encoding="utf-8")
            real_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
            (res_dir / "h3_trajectory_geometry.json").write_text(json.dumps(real_h3), encoding="utf-8")
            h3b_docs = {
                "paper/redraft_geometry.md": real_paper,
                "README.md": real_readme,
            }
            rep_h3b = self.vpn.VerifierReport()
            self.vpn._verify_h3_tables_and_claims(root, h3b_docs, allow_pending=set(), report=rep_h3b)
            self.assertEqual(rep_h3b.errors, [], f"Unexpected H3b errors: {rep_h3b.errors}")

            # H3b negative test: non-empty dict with 0 finite partial_pearson_r must FAIL (no silent pass)
            real_h3["h3b_cross_encoder_and_prose"]["partial_correlations_controlling_length_genre_5gram"] = {
                enc: {"prose_naturalness": {"lag1_cosine_raw": {"n_obs": 1440, "partial_pearson_r": None}}}
                for enc in self.vpn.H3_ALL_ENCODERS
            }
            (res_dir / "h3_trajectory_geometry.json").write_text(json.dumps(real_h3), encoding="utf-8")
            rep_h3b_bad = self.vpn.VerifierReport()
            self.vpn._verify_h3_tables_and_claims(root, h3b_docs, allow_pending=set(), report=rep_h3b_bad)
            self.assertTrue(any("0 finite partial_pearson_r" in e or "invalid partial_pearson_r" in e for e in rep_h3b_bad.errors))

    def test_verify_paper_numbers_rejects_indented_math_fence(self):
        """Indented ```math inside list items breaks GitHub GFM display math and must fail."""
        bad_doc = "1. Formula with inline $x$:\n\n   ```math\n   y = x + 1\n   ```\n"
        rep_bad = self.vpn.VerifierReport()
        summary_bad = self.vpn.check_github_mathjax_p0_gates({"bad.md": bad_doc}, rep_bad)
        self.assertEqual(summary_bad["bad.md"]["indented_math_fences"], 1)
        self.assertTrue(any("indented fenced ```math" in e for e in rep_bad.errors))

        good_doc = "**Formula with inline $x$:**\n\n```math\ny = x + 1\n```\n"
        rep_good = self.vpn.VerifierReport()
        summary_good = self.vpn.check_github_mathjax_p0_gates({"good.md": good_doc}, rep_good)
        self.assertEqual(summary_good["good.md"]["indented_math_fences"], 0)
        self.assertEqual(rep_good.errors, [])


if __name__ == "__main__":
    unittest.main()
