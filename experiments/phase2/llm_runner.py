"""Shared deterministic LLM inference & vLLM/HF loader helper for Phase 2 sessions.

Enforces:
  - enable_thinking=False + temp=0.0 on all Qwen3/3.5 models (asserted closed <think> suffix)
  - ignore_patterns=["consolidated.safetensors"] on all Mistral models
  - explicit deterministic system prompt on Olmo-3-7B and Mistral-Small-24B
  - HF_HUB_ENABLE_HF_TRANSFER=1, --max-model-len 4096, --max-num-seqs 16, clean VRAM teardown
  - Auto-selects fp16 vs bf16 based on (torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported())
"""
from __future__ import annotations

import gc
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def ensure_inference_deps(need_vllm: bool = False):
    pkgs = []
    for mod, spec in [("hf_transfer", "hf_transfer>=0.1.9"), ("sentencepiece", "sentencepiece>=0.2")]:
        try:
            __import__(mod)
        except ImportError:
            pkgs.append(spec)
    if pkgs:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])
    if need_vllm:
        try:
            import vllm  # noqa: F401
        except ImportError:
            # Pin unified runtime spec
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", "vllm==0.34.0", "transformers>=5.16.1,<5.23.0"]
            )


def render_chat_prompt(tokenizer, user_prompt: str, model_spec: dict) -> str:
    msgs = []
    sys_msg = model_spec.get("system_prompt")
    if sys_msg:
        msgs.append({"role": "system", "content": sys_msg})
    msgs.append({"role": "user", "content": user_prompt})
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if model_spec.get("enable_thinking") is False:
        kwargs["enable_thinking"] = False
    rendered = tokenizer.apply_chat_template(msgs, **kwargs)
    if model_spec.get("enable_thinking") is False:
        assert rendered.endswith("<think>\n\n</think>\n\n"), (
            f"enable_thinking=False not honored for {model_spec['repo_id']}: tail={rendered[-60:]!r}"
        )
    return rendered


def download_pinned_snapshot(model_spec: dict) -> str:
    from huggingface_hub import snapshot_download
    ignore = list(model_spec.get("ignore_patterns") or [])
    local_dir = snapshot_download(
        repo_id=model_spec["repo_id"],
        revision=model_spec["revision"],
        ignore_patterns=ignore if ignore else None,
        token=False,
    )
    return local_dir


def generate_batch_vllm(
    model_spec: dict,
    user_prompts: list[str],
    *,
    max_tokens: int = 512,
    temperature: float = 0.0,
    seed: int = 20261204,
    max_model_len: int = 4096,
    max_num_seqs: int = 16,
    gpu_memory_utilization: float = 0.90,
) -> list[dict[str, Any]]:
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    local_dir = download_pinned_snapshot(model_spec)
    tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=False)
    rendered = [render_chat_prompt(tok, p, model_spec) for p in user_prompts]

    # Guard max_prompt_tokens (e.g., OLMo-2-32B 4096 ctx -> keep prompt < 3500 tokens)
    max_p_tok = int(model_spec.get("max_prompt_tokens", max_model_len - max_tokens - 64))
    safe_prompts = []
    input_tok_counts = []
    for r in rendered:
        ids = tok.encode(r, add_special_tokens=False)
        if len(ids) > max_p_tok:
            ids = ids[:max_p_tok]
            r = tok.decode(ids, skip_special_tokens=False)
        input_tok_counts.append(len(ids))
        safe_prompts.append(r)

    dtype_str = "bfloat16" if (torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()) else "float16"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    # Enforce eager when VRAM headroom is tight (e.g., 32B on 80GB H100) to avoid CUDA-graph OOM!
    enforce_eager = vram_gb < 90.0 and ("32B" in model_spec["repo_id"] or "24B" in model_spec["repo_id"])

    llm = LLM(
        model=local_dir,
        tokenizer=local_dir,
        dtype=dtype_str,
        trust_remote_code=False,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        gpu_memory_utilization=gpu_memory_utilization,
        enforce_eager=enforce_eager,
    )
    sp = SamplingParams(
        temperature=temperature,
        top_p=1.0 if temperature == 0.0 else 0.95,
        max_tokens=max_tokens,
        seed=seed,
    )
    outs = llm.generate(safe_prompts, sp)
    results = []
    for inp_n, o in zip(input_tok_counts, outs):
        comp = o.outputs[0]
        text = comp.text.strip()
        # Strip any residual empty think block if present
        text = re.sub(r"^\s*<think>\s*</think>\s*", "", text)
        results.append({
            "text": text,
            "input_tokens": int(inp_n),
            "output_tokens": len(comp.token_ids),
            "finish_reason": str(comp.finish_reason),
        })
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return results


def generate_batch_hf(
    model_spec: dict,
    user_prompts: list[str],
    *,
    max_tokens: int = 512,
    temperature: float = 0.0,
    seed: int = 20261204,
    batch_size: int = 8,
    use_4bit: bool = False,
) -> list[dict[str, Any]]:
    """Batched left-padded HF generation (handles Qwen3.5-9B AutoProcessor + fallback for non-vLLM GPUs)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    local_dir = download_pinned_snapshot(model_spec)
    dtype = torch.bfloat16 if (torch.cuda.is_available() and (torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported())) else torch.float16

    is_qwen35 = "Qwen3.5" in model_spec["repo_id"]
    if is_qwen35:
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        proc = AutoProcessor.from_pretrained(local_dir, trust_remote_code=False)
        tok = proc.tokenizer
    else:
        try:
            tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=False, fix_mistral_regex=True)
        except TypeError:
            tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=False)

    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Auto-scale batch_size and quantization guard based on available VRAM and model size
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 16.0
    is_32b = "32B" in model_spec["repo_id"]
    is_24b = "24B" in model_spec["repo_id"]
    is_large = is_32b or is_24b
    is_medium = any(tag in model_spec["repo_id"] for tag in ("14B", "9B", "7B"))

    # Native BF16 whenever weights fit comfortably; NF4+BF16 compute guard if Colab assigns A100-40GB for 24B/32B or T4-16GB for 7B-14B
    if not use_4bit:
        if is_32b and vram_gb < 72.0:
            use_4bit = True
        elif is_24b and vram_gb < 54.0:
            use_4bit = True
        elif is_medium and vram_gb < 22.0:
            use_4bit = True
    if use_4bit:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes>=0.45"])
        print(f"[llm_runner] VRAM={vram_gb:.1f}GB for {model_spec['repo_id']} -> enabling NF4+BF16 guard")

    if batch_size <= 0:
        if vram_gb >= 90.0:
            batch_size = 16 if is_large else 32
        elif vram_gb >= 70.0:
            batch_size = 10 if is_large else 24
        elif vram_gb >= 36.0:
            batch_size = 8 if is_large else 16
        elif vram_gb >= 22.0:
            batch_size = 2 if is_32b else (4 if is_24b else 12)
        else:
            batch_size = 1 if is_large else (8 if ("9B" in model_spec["repo_id"] or "14B" in model_spec["repo_id"]) else 10)

    ram_gb = 12.0
    if Path("/proc/meminfo").is_file():
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                ram_gb = int(line.split()[1]) / (1024 * 1024)
    if is_32b and vram_gb < 22.0:
        raise RuntimeError(f"32B model requires >=22GB VRAM (L4/A100/G4/H100); got VRAM={vram_gb:.1f}GB")

    load_kwargs: dict[str, Any] = {
        "trust_remote_code": False,
        "low_cpu_mem_usage": True,
        "device_map": {"": 0},
    }
    if use_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=False,
        )
    else:
        load_kwargs["torch_dtype"] = dtype

    if is_qwen35:
        mdl = Qwen3_5ForConditionalGeneration.from_pretrained(local_dir, **load_kwargs).eval()
    else:
        mdl = AutoModelForCausalLM.from_pretrained(local_dir, **load_kwargs).eval()

    rendered = []
    for p in user_prompts:
        if is_qwen35:
            msgs = [{"role": "user", "content": [{"type": "text", "text": p}]}]
            r = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            assert r.endswith("<think>\n\n</think>\n\n"), f"Qwen3.5 thinking guard failed: {r[-40:]!r}"
            rendered.append(r)
        else:
            rendered.append(render_chat_prompt(tok, p, model_spec))

    results: list[dict[str, Any] | None] = [None] * len(rendered)
    do_sample = temperature > 0.0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_tokens,
        "do_sample": do_sample,
        "use_cache": True,
        "pad_token_id": tok.pad_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.95

    # Length-sorted batching minimizes left-padding waste while preserving exact input order (with OOM auto-backoff + progress logs)
    import time as _time
    t_gen = _time.time()
    order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]))
    cur_bs = batch_size
    pos = 0
    done_n = 0
    next_log = max(cur_bs * 4, 32)
    print(f"[llm_runner] Generating {len(rendered)} items on {model_spec['repo_id']} (bs={cur_bs}, max_new_tokens={max_tokens}, use_4bit={use_4bit})", flush=True)
    while pos < len(order):
        idxs = order[pos : pos + cur_bs]
        chunk = [rendered[k] for k in idxs]
        try:
            enc = tok(chunk, padding=True, truncation=True, max_length=3584, return_tensors="pt").to("cuda:0")
            in_len = int(enc["input_ids"].shape[1])
            attn_lens = enc["attention_mask"].sum(dim=1).tolist()
            with torch.inference_mode():
                out_ids = mdl.generate(**enc, **gen_kwargs)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if cur_bs <= 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            print(f"[llm_runner] OOM backoff -> bs={cur_bs}", flush=True)
            continue
        pos += len(idxs)
        done_n += len(idxs)
        for idx_b, orig_i in enumerate(idxs):
            new_ids = out_ids[idx_b, in_len:]
            # Trim trailing pad tokens
            eos_id = tok.eos_token_id
            ids_list = new_ids.tolist()
            while ids_list and ids_list[-1] == tok.pad_token_id and tok.pad_token_id != eos_id:
                ids_list.pop()
            text = tok.decode(ids_list, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
            text = re.sub(r"^\s*<think>\s*</think>\s*", "", text)
            results[orig_i] = {
                "text": text,
                "input_tokens": int(attn_lens[idx_b]),
                "output_tokens": len(ids_list),
                "finish_reason": "length" if len(ids_list) >= max_tokens else "stop",
            }
        if done_n >= next_log or done_n == len(order):
            print(f"[llm_runner] Progress {done_n}/{len(order)} in {_time.time() - t_gen:.1f}s (bs={cur_bs})", flush=True)
            next_log += max(cur_bs * 4, 32)

    del mdl
    gc.collect()
    torch.cuda.empty_cache()
    return [r for r in results if r is not None]


def generate_multi_seed_hf(
    model_spec: dict,
    seed_prompts: list[tuple[int, list[str]]],
    *,
    max_tokens: int = 512,
    temperature: float = 0.7,
    batch_size: int = 0,
    use_4bit: bool = False,
) -> dict[int, list[dict[str, Any]]]:
    """Single-model-load multi-seed HF generation (loads weights ONCE across all K seeds)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local_dir = download_pinned_snapshot(model_spec)
    dtype = torch.bfloat16 if (torch.cuda.is_available() and (torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported())) else torch.float16

    is_qwen35 = "Qwen3.5" in model_spec["repo_id"]
    if is_qwen35:
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        proc = AutoProcessor.from_pretrained(local_dir, trust_remote_code=False)
        tok = proc.tokenizer
    else:
        try:
            tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=False, fix_mistral_regex=True)
        except TypeError:
            tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=False)

    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 16.0
    is_32b = "32B" in model_spec["repo_id"]
    is_24b = "24B" in model_spec["repo_id"]
    is_large = is_32b or is_24b
    is_medium = any(tag in model_spec["repo_id"] for tag in ("14B", "9B", "7B"))

    if not use_4bit:
        if is_32b and vram_gb < 72.0:
            use_4bit = True
        elif is_24b and vram_gb < 54.0:
            use_4bit = True
        elif is_medium and vram_gb < 22.0:
            use_4bit = True
    if use_4bit:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes>=0.45"])

    if batch_size <= 0:
        if vram_gb >= 90.0:
            batch_size = 16 if is_large else 32
        elif vram_gb >= 70.0:
            batch_size = 10 if is_large else 24
        elif vram_gb >= 36.0:
            batch_size = 8 if is_large else 16
        elif vram_gb >= 22.0:
            batch_size = 2 if is_32b else (4 if is_24b else 12)
        else:
            batch_size = 1 if is_large else (8 if ("9B" in model_spec["repo_id"] or "14B" in model_spec["repo_id"]) else 10)

    load_kwargs: dict[str, Any] = {
        "trust_remote_code": False,
        "low_cpu_mem_usage": True,
        "device_map": {"": 0},
    }
    if use_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=False,
        )
    else:
        load_kwargs["torch_dtype"] = dtype

    if is_qwen35:
        mdl = Qwen3_5ForConditionalGeneration.from_pretrained(local_dir, **load_kwargs).eval()
    else:
        mdl = AutoModelForCausalLM.from_pretrained(local_dir, **load_kwargs).eval()

    do_sample = temperature > 0.0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_tokens,
        "do_sample": do_sample,
        "use_cache": True,
        "pad_token_id": tok.pad_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.95

    out_by_seed: dict[int, list[dict[str, Any]]] = {}
    for seed, user_prompts in seed_prompts:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        rendered = []
        for p in user_prompts:
            if is_qwen35:
                msgs = [{"role": "user", "content": [{"type": "text", "text": p}]}]
                r = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                assert r.endswith("<think>\n\n</think>\n\n"), f"Qwen3.5 thinking guard failed: {r[-40:]!r}"
                rendered.append(r)
            else:
                rendered.append(render_chat_prompt(tok, p, model_spec))

        results: list[dict[str, Any] | None] = [None] * len(rendered)
        import time as _time
        t_gen = _time.time()
        order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]))
        cur_bs = batch_size
        pos = 0
        done_n = 0
        next_log = max(cur_bs * 4, 32)
        print(f"[llm_runner] Multi-seed seed={seed}: {len(rendered)} items on {model_spec['repo_id']} (bs={cur_bs}, max_new_tokens={max_tokens}, use_4bit={use_4bit})", flush=True)
        while pos < len(order):
            idxs = order[pos : pos + cur_bs]
            chunk = [rendered[k] for k in idxs]
            try:
                enc = tok(chunk, padding=True, truncation=True, max_length=3584, return_tensors="pt").to("cuda:0")
                in_len = int(enc["input_ids"].shape[1])
                attn_lens = enc["attention_mask"].sum(dim=1).tolist()
                with torch.inference_mode():
                    out_ids = mdl.generate(**enc, **gen_kwargs)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs <= 1:
                    raise
                cur_bs = max(1, cur_bs // 2)
                print(f"[llm_runner] Multi-seed OOM backoff -> bs={cur_bs}", flush=True)
                continue
            pos += len(idxs)
            done_n += len(idxs)
            for idx_b, orig_i in enumerate(idxs):
                new_ids = out_ids[idx_b, in_len:]
                eos_id = tok.eos_token_id
                ids_list = new_ids.tolist()
                while ids_list and ids_list[-1] == tok.pad_token_id and tok.pad_token_id != eos_id:
                    ids_list.pop()
                text = tok.decode(ids_list, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
                text = re.sub(r"^\s*<think>\s*</think>\s*", "", text)
                results[orig_i] = {
                    "text": text,
                    "input_tokens": int(attn_lens[idx_b]),
                    "output_tokens": len(ids_list),
                    "finish_reason": "length" if len(ids_list) >= max_tokens else "stop",
                }
            if done_n >= next_log or done_n == len(order):
                print(f"[llm_runner] Multi-seed seed={seed} progress {done_n}/{len(order)} in {_time.time() - t_gen:.1f}s (bs={cur_bs})", flush=True)
                next_log += max(cur_bs * 4, 32)
        out_by_seed[seed] = [r for r in results if r is not None]

    del mdl
    gc.collect()
    torch.cuda.empty_cache()
    return out_by_seed


def parse_json_object(raw_text: str) -> dict | None:
    """Robustly extract the first valid JSON object from an LLM response."""
    raw = raw_text.strip()
    raw = re.sub(r"^\s*<think>.*?</think>\s*", "", raw, flags=re.S)
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", raw):
        try:
            obj, _ = decoder.raw_decode(raw, m.start())
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None
