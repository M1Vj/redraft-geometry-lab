#!/usr/bin/env python3
"""Deterministically package the reviewed runner and invented fixtures; no network."""
import argparse
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
PACKAGES = ['transformers==5.19.0', 'accelerate==1.15.0', 'huggingface-hub==2.4.0', 'safetensors==0.8.0']


def cell(kind, text):
    value = {'cell_type': kind, 'id': hashlib.sha256((kind + text).encode()).hexdigest()[:12], 'metadata': {}, 'source': text.splitlines(keepends=True)}
    if kind == 'code':
        value.update(execution_count=None, outputs=[])
    return value


def notebook():
    files = {name: (BASE / name).read_text(encoding='utf-8') for name in ['quality_pilot.py', 'fixtures/quality_pilot_v1.json']}
    hashes = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()}
    cells = [cell('markdown', '''# Redraft quality-only pilot: self-contained notebook

**Not run on a GPU. Not a trained model or evidence of faithful rewrites.**

Four invented source paragraphs; ordinary rewrite versus supplied claim-preserving structural plan; one call per arm/source, matched 512-token output ceilings. Input-token cost is not matched. Claims/plans are manually supplied, not a validated extractor. No detector calls, private drafts, credentials, Drive mount, private GitHub authorization, cloud allocation, or automatic purchase.

Default **Run all** only extracts the bundled files and creates an offline dry-run manifest. Installation, public-weight download, preflight and generation are separately disabled. Do not connect an unapproved paid accelerator merely to run this notebook. Account choice, runtime type, and compute spending approval must be settled independently. A standard 24 GB L4 does not satisfy the conservative 26 GiB free-GPU gate; an A100 is not thereby authorized or guaranteed available.

Author unit tests and independent fake-runtime checks validate harness behavior, not the real model. Live compatibility, tokenization, VRAM fit and rewrite quality remain untested. See the private repository's `docs/quality-pilot-runtime.md` for limitations and review protocol.
''')]
    cells.append(cell('code', 'from pathlib import Path\nimport hashlib, json, os, subprocess, sys\n'
        'ROOT = Path.cwd() / "redraft-quality-pilot-notebook"\nROOT.mkdir(exist_ok=True)\n'
        + 'BUNDLED_FILES = ' + repr(files) + '\nEXPECTED_HASHES = ' + repr(hashes) + '\n'
        + '''for name, text in BUNDLED_FILES.items():
    assert hashlib.sha256(text.encode()).hexdigest() == EXPECTED_HASHES[name]
    destination = ROOT / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.read_text(encoding="utf-8") != text:
        raise RuntimeError("Refusing to overwrite changed bundled file: " + name)
    destination.write_text(text, encoding="utf-8")
print("Bundled runner/fixtures verified. No model loaded or fetched.")
'''))
    cells.append(cell('code', '''# This uses only the Python standard library. Reuse of an output directory is refused.
DRY_OUTPUT = ROOT / "dry-run-01"
subprocess.run([sys.executable, str(ROOT / "quality_pilot.py"), "--output", str(DRY_OUTPUT)], check=True)
print(json.loads((DRY_OUTPUT / "result.json").read_text()))
'''))
    cells.append(cell('markdown', '''## Optional preparation — do not enable until independently authorized

The pinned public [Qwen3.5-9B artifact](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) is Apache-2.0 and requires approximately 19.31 GB parameter storage before runtime overhead. No model inference API is used. Downloading weights is separate from running generation; neither step approves cloud allocation.

The optional install step pins direct official PyPI packages: [Transformers 5.19.0](https://pypi.org/project/transformers/5.19.0/), [Accelerate 1.15.0](https://pypi.org/project/accelerate/1.15.0/), [Hub 2.4.0](https://pypi.org/project/huggingface-hub/2.4.0/), [Safetensors 0.8.0](https://pypi.org/project/safetensors/0.8.0/). Their combination has **not** been installed or GPU-tested here; transitive dependencies are resolved by pip, not fully locked. Existing official Colab PyTorch CUDA installation is retained; no arbitrary CUDA wheel is installed. [Transformers 5.19 dependency requirements](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/dependency_versions_table.py) support the declared versions.

Every heavy step checks real GPU/RAM capability first. Download also requires at least 30 GiB free cache disk and verifies the public official repository, exact commit and license. Only safetensors and necessary metadata/tokenizer files are fetched, anonymously; no Python model code or pickle weights. Standard cache transport integrity is not independent cryptographic verification of every model byte. All cells below remain disabled by default.
'''))
    cells.append(cell('code', '''# Each flag is intentionally independent. Flags do not establish billing authority.
AUTHORIZED_RUNTIME = False
INSTALL_DEPENDENCIES = False
DOWNLOAD_WEIGHTS = False
RUN_PREFLIGHT = False
RUN_GENERATION = False

MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
CACHE = ROOT / "hf-cache" / "hub"
os.environ["HF_HUB_CACHE"] = str(CACHE)
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_ENDPOINT"] = "https://huggingface.co"

def check_authorized_resources():
    if AUTHORIZED_RUNTIME is not True:
        raise RuntimeError("Account/runtime/no-unapproved-spending confirmation required")
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Need existing CUDA GPU with native BF16; no CPU fallback")
    free, total = torch.cuda.mem_get_info(0)
    memory = Path("/proc/meminfo").read_text()
    ram = next((int(line.split()[1]) * 1024 for line in memory.splitlines() if line.startswith("MemAvailable:")), 0)
    if free < 26 * 1024**3 or ram < 8 * 1024**3:
        raise RuntimeError("Need >=26 GiB free GPU and >=8 GiB available host RAM; not a fit guarantee")
    return {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "free_gpu_bytes": free, "available_ram_bytes": ram}
'''))
    cells.append(cell('code', 'if INSTALL_DEPENDENCIES:\n    check_authorized_resources()\n'
        + '    subprocess.run([sys.executable, "-m", "pip", "install", "--only-binary=:all:", "--index-url", "https://pypi.org/simple", '
        + ', '.join(repr(p) for p in PACKAGES) + '], check=True)\n'
        + '    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)\n'
        + 'else:\n    print("Package installation disabled; nothing installed.")\n'))
    cells.append(cell('code', '''if DOWNLOAD_WEIGHTS:
    resources = check_authorized_resources()
    import shutil
    CACHE.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(CACHE).free < 30 * 1024**3:
        raise RuntimeError("Need >=30 GiB free cache disk before public artifact setup")
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi(endpoint="https://huggingface.co", token=False)
    info = api.model_info(MODEL, revision=REVISION)
    card = info.card_data.to_dict() if info.card_data else {}
    if info.id != MODEL or info.sha != REVISION or info.private or card.get("license") != "apache-2.0":
        raise RuntimeError("Public official artifact/revision/license check failed")
    snapshot = snapshot_download(repo_id=MODEL, revision=REVISION, cache_dir=str(CACHE),
        token=False, endpoint="https://huggingface.co", max_workers=2,
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt", "LICENSE", "README.md"])
    (ROOT / "weight-setup.json").write_text(json.dumps({"model": MODEL, "revision": REVISION,
        "snapshot": snapshot, "resources_before_download": resources, "generation_calls": 0}, indent=2))
    print("Public pinned artifact cached; no model call performed. Preflight still required.")
else:
    print("Weight download disabled; no model fetched.")
'''))
    cells.append(cell('code', '''PREFLIGHT_PASSED = False
if RUN_PREFLIGHT:
    check_authorized_resources()
    preflight_output = ROOT / "preflight-01"
    completed = subprocess.run([sys.executable, str(ROOT / "quality_pilot.py"),
        "--mode", "preflight", "--output", str(preflight_output)])
    PREFLIGHT_PASSED = completed.returncode == 0 and json.loads((preflight_output / "result.json").read_text()).get("status") == "preflight_only"
    if not PREFLIGHT_PASSED:
        raise RuntimeError("Preflight blocked; inspect result.json. Do not run generation.")
else:
    print("Real tokenization/GPU preflight not run.")
'''))
    cells.append(cell('code', '''if RUN_GENERATION:
    check_authorized_resources()
    if PREFLIGHT_PASSED is not True:
        raise RuntimeError("A successful explicit preflight is required first")
    live_output = ROOT / "live-run-01"
    subprocess.run([sys.executable, str(ROOT / "quality_pilot.py"), "--mode", "generate",
        "--acknowledge-authorized-local-compute", "--output", str(live_output)], check=True)
    print("Inspect all raw outputs/errors and blind-review.json. Do not infer semantic success from completion.")
else:
    print("Generation disabled; zero live model calls.")
'''))
    cells.append(cell('markdown', '''## Preserve and review results

Download the run directory through the notebook file browser; do not print credentials, connect Drive, or publish private results. Keep all manifest, runtime, journal, raw-output and error files. Give reviewers only `blind-review.json`; keep `blind-key.json` and source code separate. A started journal entry without completion is an unknown outcome; do not retry or change the output directory to hide a consumed attempt. A hard kill may leave the last review export stale, so the fsynced journal is authoritative.

Optional cells above were packaged and default-disabled behavior tested offline. Dependency installation, public 9B download, actual tokenization, GPU model loading and generation are **not executed validation results**. This notebook does not demonstrate a trained model or improved humanization. Test completion is not factual correctness; review every claim and qualifier.
'''))
    return {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python'}, 'quality_pilot': {'bundled_sha256': hashes, 'live_execution': 'not_run'}}, 'cells': cells}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=BASE / 'quality_pilot.ipynb')
    parser.add_argument('--check', action='store_true', help='Fail if existing notebook differs from deterministic package')
    args = parser.parse_args()
    content = json.dumps(notebook(), ensure_ascii=False, indent=2) + '\n'
    if args.check:
        if args.output.read_text(encoding='utf-8') != content:
            raise SystemExit('Notebook is stale or modified; review before regeneration')
        print('Notebook matches current bundled runner/fixtures.')
    else:
        args.output.write_text(content, encoding='utf-8')
        print(args.output)


if __name__ == '__main__':
    main()
