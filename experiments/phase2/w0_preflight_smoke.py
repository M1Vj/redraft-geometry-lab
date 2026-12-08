#!/usr/bin/env python3
"""W0.1 Preflight Smoke: Verify runtime, torch>=2.6 .bin guard, opposite id2label NLI,
MiniCheck-Flan-T5-Large seq2seq scoring, Qwen3/3.5 thinking-off & Mistral/OLMo templates,
and parquet-native dataset streaming on Colab GPU (T4 HIGH_RAM or higher).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

OUT_DIR = Path("/content/redraft_phase2_out/w0")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _pip_ensure():
    pkgs = []
    for mod, spec in [
        ("hf_transfer", "hf_transfer>=0.1.9"),
        ("datasets", "datasets>=3.0"),
        ("sentencepiece", "sentencepiece>=0.2"),
    ]:
        try:
            __import__(mod)
        except ImportError:
            pkgs.append(spec)
    if pkgs:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def main():
    t0 = time.time()
    _pip_ensure()
    import torch
    import transformers
    import datasets
    from huggingface_hub import HfApi
    from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer

    # Ensure we import our local config.py (handles both python CLI and Jupyter stream_exec)
    here = Path(__file__).resolve().parent if "__file__" in globals() else Path("/content/redraft-phase2")
    for p in ["/content/redraft-phase2", str(here)]:
        if p not in sys.path and Path(p).exists():
            sys.path.insert(0, p)
    from config import DATASETS, MODELS

    torch_ver = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    assert torch_ver >= (2, 6), f"torch>=2.6 required for .bin loaders (MiniCheck, bge-m3); got {torch.__version__}"
    assert torch.cuda.is_available(), "CUDA GPU required"
    gpu_name = torch.cuda.get_device_name(0)
    bf16_ok = bool((torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()))
    compute_dtype = torch.bfloat16 if bf16_ok else torch.float16
    device = torch.device("cuda:0")

    receipt = {
        "burst": "W0.1",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "gpu": gpu_name,
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
        "bf16_supported": bf16_ok,
        "selected_dtype": str(compute_dtype),
        "checks": {},
    }

    # 1. Verify opposite id2label ordering on DeBERTa vs RoBERTa
    deb_cfg = AutoConfig.from_pretrained(MODELS["deberta_nli"]["repo_id"], revision=MODELS["deberta_nli"]["revision"], trust_remote_code=False)
    rob_cfg = AutoConfig.from_pretrained(MODELS["roberta_nli"]["repo_id"], revision=MODELS["roberta_nli"]["revision"], trust_remote_code=False)
    deb_map = {int(k): str(v).lower() for k, v in deb_cfg.id2label.items()}
    rob_map = {int(k): str(v).lower() for k, v in rob_cfg.id2label.items()}
    assert deb_map[0] == "entailment" and deb_map[2] == "contradiction", f"Unexpected DeBERTa id2label: {deb_map}"
    assert rob_map[2] == "entailment" and rob_map[0] == "contradiction", f"Unexpected RoBERTa id2label: {rob_map}"
    receipt["checks"]["nli_id2label"] = {"deberta": deb_map, "roberta": rob_map, "ok": True}
    print("[W0.1] NLI opposite id2label verified:", deb_map, "vs", rob_map)

    # 2. Verify MiniCheck-Flan-T5-Large seq2seq loader & live positive vs negated separation
    mc_id = MODELS["minicheck"]["repo_id"]
    mc_rev = MODELS["minicheck"]["revision"]
    mc_tok = AutoTokenizer.from_pretrained(mc_id, revision=mc_rev, trust_remote_code=False)
    mc_model = AutoModelForSeq2SeqLM.from_pretrained(mc_id, revision=mc_rev, torch_dtype=compute_dtype, trust_remote_code=False).to(device).eval()
    yes_id = mc_tok.encode("1", add_special_tokens=False)[0]
    no_id = mc_tok.encode("0", add_special_tokens=False)[0]

    def score_mc(doc: str, claim: str) -> float:
        prompt = f"predict: {doc}\nclaim: {claim}"
        enc = mc_tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to(device)
        dec = torch.tensor([[mc_model.config.decoder_start_token_id]], device=device)
        with torch.inference_mode():
            logits = mc_model(**enc, decoder_input_ids=dec).logits[0, 0]
            probs = torch.softmax(torch.stack([logits[no_id], logits[yes_id]]).float(), dim=-1)
        return float(probs[1].item())

    p_pos = score_mc("The study did not establish a causal link between dosage and recovery.", "The study did not establish a causal link.")
    p_neg = score_mc("The study did not establish a causal link between dosage and recovery.", "The study established a causal link.")
    assert p_pos > 0.7 and p_neg < 0.3, f"MiniCheck sanity failed: pos={p_pos}, neg={p_neg}"
    receipt["checks"]["minicheck_seq2seq"] = {"yes_id": int(yes_id), "no_id": int(no_id), "p_supported": round(p_pos, 5), "p_contradicted": round(p_neg, 5), "ok": True}
    print(f"[W0.1] MiniCheck-Flan-T5-Large verified: pos={p_pos:.4f}, neg={p_neg:.4f}")
    del mc_model
    torch.cuda.empty_cache()

    # 3. Verify chat templates: Qwen3/3.5 enable_thinking=False + OLMo-3 & Mistral-Small-24B deterministic system prompts
    template_checks = {}
    for key in ["qwen35_9b", "qwen3_14b", "qwen3_32b"]:
        tok = AutoTokenizer.from_pretrained(MODELS[key]["repo_id"], revision=MODELS[key]["revision"], trust_remote_code=False)
        rendered = tok.apply_chat_template([{"role": "user", "content": "Hello."}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        has_closed_think = rendered.endswith("<think>\n\n</think>\n\n")
        template_checks[key] = {"ends_with_closed_think": has_closed_think, "tail": repr(rendered[-40:])}
        assert has_closed_think, f"{key} did not honor enable_thinking=False: {rendered[-60:]!r}"

    for key in ["olmo3_7b", "mistral_small_24b"]:
        tok = AutoTokenizer.from_pretrained(MODELS[key]["repo_id"], revision=MODELS[key]["revision"], trust_remote_code=False)
        sys_msg = MODELS[key]["system_prompt"]
        rendered = tok.apply_chat_template(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": "Hello."}],
            tokenize=False, add_generation_prompt=True,
        )
        no_funcs = "<functions>" not in rendered
        has_sys = sys_msg in rendered
        template_checks[key] = {"has_explicit_system": has_sys, "no_injected_functions": no_funcs}
        assert has_sys and no_funcs, f"{key} chat template guard failed"
    receipt["checks"]["chat_templates"] = template_checks
    print("[W0.1] Chat template guards passed for all 5 models.")

    # 4. Verify Mistral consolidated.safetensors ignore_patterns metadata
    api = HfApi()
    mistral_guard = {}
    for key in ["mistral_7b", "mistral_small_24b"]:
        files = api.list_repo_files(MODELS[key]["repo_id"], revision=MODELS[key]["revision"])
        has_consolidated = "consolidated.safetensors" in files
        sharded = [f for f in files if f.startswith("model-") and f.endswith(".safetensors")]
        mistral_guard[key] = {
            "has_consolidated_trap": has_consolidated,
            "sharded_count": len(sharded),
            "ignore_patterns": MODELS[key]["ignore_patterns"],
        }
        assert "consolidated.safetensors" in MODELS[key]["ignore_patterns"] and len(sharded) > 0
    receipt["checks"]["mistral_double_download_guard"] = mistral_guard
    print("[W0.1] Mistral consolidated.safetensors guard verified:", mistral_guard)

    # 5. Verify all 7 HF dataset parquet streams
    ds_checks = {}
    for name, spec in DATASETS.items():
        if name == "pubmedqa_unlabeled":
            continue
        ds = datasets.load_dataset(spec["repo_id"], spec["config"], split=spec["split"], revision=spec["revision"], streaming=True)
        row = next(iter(ds))
        ds_checks[name] = {"columns": sorted(list(row.keys()))[:10], "ok": True}
    receipt["checks"]["datasets_streaming"] = ds_checks
    print("[W0.1] All 7 parquet datasets streamed cleanly:", list(ds_checks.keys()))

    receipt["elapsed_seconds"] = round(time.time() - t0, 2)
    payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    out_file = OUT_DIR / "w0_preflight_receipt.json"
    out_file.write_text(payload, encoding="utf-8")
    sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(f"EMIT_JSON: {json.dumps({'status': 'ok', 'receipt_sha256': sha, 'elapsed_s': receipt['elapsed_seconds']})}")


if __name__ == "__main__":
    main()
