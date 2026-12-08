"""Offline configuration integrity tests for Phase 2 v2.1 scripts.

Kept strictly under `experiments/tests/` (never inside `tests/`) so repository CI
remains 100% pure-NumPy/stdlib with zero ML or network dependencies.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import re
import unittest

SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
REPO_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")


def _load_phase2_config():
    repo_root = Path(__file__).resolve().parents[2]
    config_path = repo_root / "experiments" / "phase2" / "config.py"
    spec = importlib.util.spec_from_file_location("phase2_config", config_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load Phase 2 config from {config_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestPhase2ScriptsConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = _load_phase2_config()

    def test_seed_and_runtime_pins(self):
        self.assertEqual(self.cfg.SEED, 20261204)
        pins = self.cfg.RUNTIME_PINS
        self.assertEqual(pins["vllm"], "0.34.0")
        self.assertEqual(pins["transformers_spec"], "transformers>=5.16.1,<5.23.0")
        self.assertEqual(pins["min_torch"], "2.6.0")
        self.assertTrue(pins["hf_transfer"])
        self.assertEqual(pins["vllm_max_model_len"], 4096)
        self.assertEqual(pins["vllm_max_num_seqs"], 16)

    def test_all_16_models_have_40_char_immutable_sha_pins(self):
        models = self.cfg.MODELS
        self.assertEqual(len(models), 16, f"Expected exactly 16 pinned models, found {len(models)}")
        for key, spec in models.items():
            with self.subTest(model=key):
                self.assertIn("repo_id", spec)
                self.assertIn("revision", spec)
                self.assertRegex(spec["repo_id"], REPO_ID_RE)
                self.assertRegex(
                    spec["revision"],
                    SHA40_RE,
                    f"Model {key} revision must be a 40-char lowercase hex commit SHA",
                )

    def test_all_8_datasets_have_40_char_immutable_sha_pins(self):
        datasets = self.cfg.DATASETS
        self.assertEqual(len(datasets), 8, f"Expected exactly 8 pinned datasets, found {len(datasets)}")
        for key, spec in datasets.items():
            with self.subTest(dataset=key):
                self.assertIn("repo_id", spec)
                self.assertIn("revision", spec)
                self.assertIn("config", spec)
                self.assertIn("split", spec)
                self.assertRegex(spec["repo_id"], REPO_ID_RE)
                self.assertRegex(
                    spec["revision"],
                    SHA40_RE,
                    f"Dataset {key} revision must be a 40-char lowercase hex commit SHA",
                )

    def test_cross_family_judges_zero_self_family_overlap(self):
        models = self.cfg.MODELS
        judges_map = self.cfg.CROSS_FAMILY_JUDGES
        self.assertEqual(set(judges_map.keys()), {"qwen35_9b", "olmo3_7b", "mistral_7b"})
        for gen_key, judge_keys in judges_map.items():
            with self.subTest(generator=gen_key):
                self.assertIn(gen_key, models)
                self.assertEqual(len(judge_keys), 2, f"{gen_key} must have exactly 2 cross-family judges")
                self.assertEqual(len(set(judge_keys)), 2, f"{gen_key} judges must be distinct")
                gen_family = models[gen_key]["family"]
                for judge_key in judge_keys:
                    self.assertIn(judge_key, models)
                    self.assertNotEqual(judge_key, gen_key)
                    judge_family = models[judge_key]["family"]
                    self.assertNotEqual(
                        judge_family,
                        gen_family,
                        f"Self-family grading leak: generator {gen_key} ({gen_family}) vs judge {judge_key} ({judge_family})",
                    )

    def test_opposite_id2label_expectations_deberta_vs_roberta(self):
        deb = self.cfg.MODELS["deberta_nli"]
        rob = self.cfg.MODELS["roberta_nli"]
        self.assertEqual(deb["expected_entailment_idx"], 0)
        self.assertEqual(deb["expected_contradiction_idx"], 2)
        self.assertEqual(rob["expected_entailment_idx"], 2)
        self.assertEqual(rob["expected_contradiction_idx"], 0)
        self.assertNotEqual(deb["expected_entailment_idx"], rob["expected_entailment_idx"])
        self.assertNotEqual(deb["expected_contradiction_idx"], rob["expected_contradiction_idx"])

    def test_enable_thinking_false_on_all_qwen3_and_qwen35_models(self):
        models = self.cfg.MODELS
        qwen_chat_keys = [
            key
            for key, spec in models.items()
            if spec.get("family") == "qwen"
            or (spec["repo_id"].startswith("Qwen/Qwen3") and "Embedding" not in spec["repo_id"])
        ]
        self.assertEqual(set(qwen_chat_keys), {"qwen35_9b", "qwen3_14b", "qwen3_32b"})
        for key in qwen_chat_keys:
            with self.subTest(model=key):
                self.assertIs(
                    models[key].get("enable_thinking"),
                    False,
                    f"{key} must explicitly enforce enable_thinking=False",
                )

    def test_consolidated_safetensors_ignored_on_both_mistral_models(self):
        models = self.cfg.MODELS
        mistral_keys = [
            key
            for key, spec in models.items()
            if spec.get("family") == "mistral" or spec["repo_id"].startswith("mistralai/")
        ]
        self.assertEqual(set(mistral_keys), {"mistral_7b", "mistral_small_24b"})
        for key in mistral_keys:
            with self.subTest(model=key):
                ignore_patterns = models[key].get("ignore_patterns", [])
                self.assertIn(
                    "consolidated.safetensors",
                    ignore_patterns,
                    f"{key} must exclude consolidated.safetensors to avoid double downloads",
                )

    def test_deterministic_system_prompts_on_olmo3_and_mistral_small(self):
        models = self.cfg.MODELS
        for key in ("olmo3_7b", "mistral_small_24b"):
            with self.subTest(model=key):
                prompt = models[key].get("system_prompt")
                self.assertIsInstance(prompt, str)
                self.assertTrue(prompt.strip(), f"{key} must define a non-empty deterministic system_prompt")
                self.assertNotIn("strftime", prompt)
                self.assertNotIn("<functions>", prompt)

    def test_bin_loader_guards_and_olmo2_prompt_limit(self):
        models = self.cfg.MODELS
        self.assertTrue(models["minicheck"].get("requires_torch_bin_guard"))
        self.assertTrue(models["bge_m3"].get("requires_torch_bin_guard"))
        self.assertLessEqual(models["olmo2_32b"].get("max_prompt_tokens", 99999), 3500)

    def test_all_prompt_templates_format_cleanly(self):
        import ast

        def _const(rel_path: str, name: str) -> str:
            repo_root = Path(__file__).resolve().parents[2]
            tree = ast.parse((repo_root / rel_path).read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id == name:
                            return ast.literal_eval(node.value)
            raise KeyError(f"{name} missing in {rel_path}")

        w = _const("experiments/phase2/w2_4_witness.py", "WITNESS_PROMPT").format(
            source="Source {x}", candidate="Cand {y}"
        )
        ex = _const("experiments/phase2/w3_h2_extract_ledgers.py", "EXTRACT_PROMPT").format(
            genre="scientific_abstract", source="Eq {a=1}"
        )
        au = _const("experiments/phase2/w3_h2_extract_ledgers.py", "AUDIT_PROMPT").format(
            source="Source {x}", ledger_json='{"claims": []}'
        )
        ju = _const("experiments/phase2/w5_h2_blind_adjudicate.py", "JUDGE_PROMPT").format(
            source="Source {x}", candidate="Cand {y}"
        )
        self.assertIn("certainty_inflated_or_attribution_dropped", w)
        self.assertIn("expected_answer", ex)
        self.assertIn("omission_rate", au)
        self.assertIn("templated_slot_narration_flag", ju)


if __name__ == "__main__":
    unittest.main()
