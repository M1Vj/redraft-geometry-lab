"""Pinned Phase 2 v2.1 configuration, immutable Hugging Face SHAs, and runtime guards.

All model and dataset revisions below were live-verified on Hugging Face Hub (`gated=False`,
permissive licenses, `trust_remote_code=False`, parquet-native datasets).
"""
from __future__ import annotations

SEED = 20261204

# Unified GPU runtime pins
RUNTIME_PINS = {
    "vllm": "0.34.0",
    "transformers_spec": "transformers>=5.16.1,<5.23.0",
    "min_torch": "2.6.0",
    "hf_transfer": True,
    "vllm_max_model_len": 4096,
    "vllm_max_num_seqs": 16,
}

# Pinned Open-Weight Models (100% gated=False, immutable SHAs)
MODELS = {
    # Generators (H2 / H4)
    "qwen35_9b": {
        "repo_id": "Qwen/Qwen3.5-9B",
        "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "family": "qwen",
        "enable_thinking": False,
        "ignore_patterns": [],
    },
    "olmo3_7b": {
        "repo_id": "allenai/Olmo-3-7B-Instruct",
        "revision": "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc",
        "family": "olmo",
        "enable_thinking": None,
        "ignore_patterns": [],
        # Explicit deterministic system message suppresses <functions></functions> template default
        "system_prompt": "You are a precise academic editor. Follow all factual, modality, and formatting instructions strictly.",
    },
    "mistral_7b": {
        "repo_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "revision": "c170c708c41dac9275d15a8fff4eca08d52bab71",
        "family": "mistral",
        "enable_thinking": None,
        "ignore_patterns": ["consolidated.safetensors"],  # Prevents 28.99 GB double-download
    },
    # Encoders (H1 / H3)
    "minilm": {
        "repo_id": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "family": "bert_minilm",
        "dim": 384,
        "max_ctx": 512,
        "prefix": "",
        "pooling": "mean",
    },
    "e5_large": {
        "repo_id": "intfloat/e5-large-v2",
        "revision": "f169b11e22de13617baa190a028a32f3493550b6",
        "family": "bert_e5",
        "dim": 1024,
        "max_ctx": 512,
        "prefix": "passage: ",
        "pooling": "mean",
    },
    "bge_m3": {
        "repo_id": "BAAI/bge-m3",
        "revision": "5617a9f61b028005a4858fdac845db406aefb181",
        "family": "xlm_roberta",
        "dim": 1024,
        "max_ctx": 8192,
        "prefix": "",
        "pooling": "cls",
        "requires_torch_bin_guard": True,
    },
    "modernbert_embed": {
        "repo_id": "nomic-ai/modernbert-embed-base",
        "revision": "d556a88e332558790b210f7bdbe87da2fa94a8d8",
        "family": "modernbert",
        "dim": 768,
        "max_ctx": 8192,
        "prefix": "search_document: ",
        "pooling": "mean",
    },
    "qwen3_embed_06b": {
        "repo_id": "Qwen/Qwen3-Embedding-0.6B",
        "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        "family": "qwen_decoder",
        "dim": 1024,
        "max_ctx": 32768,
        "prefix": "",
        "pooling": "last_token",
    },
    "qwen3_embed_4b": {
        "repo_id": "Qwen/Qwen3-Embedding-4B",
        "revision": "5cf2132abc99cad020ac570b19d031efec650f2b",
        "family": "qwen_decoder",
        "dim": 2560,
        "max_ctx": 40960,
        "prefix": "",
        "pooling": "last_token",
    },
    # Verifiers (H1 / H2 / H4)
    "minicheck": {
        "repo_id": "lytang/MiniCheck-Flan-T5-Large",
        "revision": "96eafd01cee2d16cf81aaa2fb226b14f422a37b3",
        "requires_torch_bin_guard": True,
    },
    "deberta_nli": {
        "repo_id": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        "revision": "b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7",
        "expected_entailment_idx": 0,
        "expected_contradiction_idx": 2,
    },
    "roberta_nli": {
        "repo_id": "FacebookAI/roberta-large-mnli",
        "revision": "2a8f12d27941090092df78e4ba6f0928eb5eac98",
        "expected_entailment_idx": 2,
        "expected_contradiction_idx": 0,
    },
    # Extractors / Auditors / Cross-Family Blind Judges / Witness
    "qwen3_14b": {
        "repo_id": "Qwen/Qwen3-14B",
        "revision": "40c069824f4251a91eefaf281ebe4c544efd3e18",
        "family": "qwen",
        "enable_thinking": False,
        "ignore_patterns": [],
    },
    "qwen3_32b": {
        "repo_id": "Qwen/Qwen3-32B",
        "revision": "9216db5781bf21249d130ec9da846c4624c16137",
        "family": "qwen",
        "enable_thinking": False,
        "ignore_patterns": [],
    },
    "mistral_small_24b": {
        "repo_id": "mistralai/Mistral-Small-24B-Instruct-2501",
        "revision": "8f4e4ef338fcc155464a42e15580e27a3bc91dd9",
        "family": "mistral",
        "enable_thinking": None,
        "ignore_patterns": ["consolidated.safetensors"],  # Prevents 94.29 GB double-download
        "system_prompt": "You are an impartial, deterministic research evaluator. Follow the JSON output schema exactly.",
    },
    "olmo2_32b": {
        "repo_id": "allenai/OLMo-2-0325-32B-Instruct",
        "revision": "6be039a1d9a088cf7f1b835cf1f570d0eac956f8",
        "family": "olmo",
        "enable_thinking": None,
        "ignore_patterns": [],
        "max_prompt_tokens": 3500,
    },
}

DATASETS = {
    "pubmedqa": {
        "repo_id": "qiaojin/PubMedQA",
        "revision": "9001f2853fb87cab8d220904e0de81ac6973b318",
        "config": "pqa_labeled",
        "split": "train",
    },
    "pubmedqa_unlabeled": {
        "repo_id": "qiaojin/PubMedQA",
        "revision": "9001f2853fb87cab8d220904e0de81ac6973b318",
        "config": "pqa_unlabeled",
        "split": "train",
    },
    "arxiv": {
        "repo_id": "ccdv/arxiv-summarization",
        "revision": "240aaf1a969b3f8cd0ade6986bfad0cd730ee288",
        "config": "section",
        "split": "test",
    },
    "cnn_dailymail": {
        "repo_id": "abisee/cnn_dailymail",
        "revision": "96df5e686bee6baa90b8bee7c28b81fa3fa6223d",
        "config": "3.0.0",
        "split": "test",
    },
    "wikipedia": {
        "repo_id": "wikimedia/wikipedia",
        "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        "config": "20231101.en",
        "split": "train",
    },
    "paws": {
        "repo_id": "google-research-datasets/paws",
        "revision": "161ece9501cf0a11f3e48bd356eaa82de46d6a09",
        "config": "labeled_final",
        "split": "test",
    },
    "wikibio_hallucination": {
        "repo_id": "potsawee/wiki_bio_gpt3_hallucination",
        "revision": "b3cfb73209a8c51582fa1d9b7fe7e45fec5529b2",
        "config": "default",
        "split": "evaluation",
    },
    "raid": {
        "repo_id": "liamdugan/raid",
        "revision": "865cac74188466cb0c3b7574a10204007b57a459",
        "config": "raid",
        "split": "train",
    },
}

# Strict Cross-Family Judge Assignment (Zero Self-Family Grading)
CROSS_FAMILY_JUDGES = {
    "qwen35_9b": ["mistral_small_24b", "olmo2_32b"],
    "olmo3_7b": ["qwen3_32b", "mistral_small_24b"],
    "mistral_7b": ["qwen3_32b", "olmo2_32b"],
}
