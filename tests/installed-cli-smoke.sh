#!/usr/bin/env bash
# Run from the repository root with the path to the isolated runtime Python.
set -euo pipefail

python=${1:?Pass the absolute path to the runtime virtualenv Python}
if [[ "$python" != /* || ! -x "$python" ]]; then
  printf 'Expected an absolute, executable virtualenv Python path\n' >&2
  exit 1
fi
"$python" -I - <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, distribution

if sys.prefix == sys.base_prefix:
    raise SystemExit("Use a disposable virtualenv, not a system Python")
try:
    distribution("redraft-geometry-lab")
except PackageNotFoundError:
    pass
else:
    raise SystemExit("Use a virtualenv without a preinstalled Redraft package")
PY
# Wheel timestamps use the checked-out source revision's stable time.
: "${SOURCE_DATE_EPOCH:?Set SOURCE_DATE_EPOCH to the checkout commit time}"
if [[ ! "$SOURCE_DATE_EPOCH" =~ ^[0-9]+$ ]]; then
  printf 'SOURCE_DATE_EPOCH must be an integer timestamp\n' >&2
  exit 1
fi
export SOURCE_DATE_EPOCH
repo=$PWD
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
unset PYTHONPATH

"$python" -m pip --isolated --no-cache-dir install --disable-pip-version-check --index-url https://pypi.org/simple \
  --force-reinstall --no-deps --only-binary=:all: --require-hashes -r "$repo/tests/minimum-build-runtime.txt"
"$python" -m pip --isolated --no-cache-dir wheel --disable-pip-version-check --no-index --no-deps \
  --no-build-isolation --wheel-dir "$scratch" "$repo"
shopt -s nullglob
wheels=("$scratch"/redraft_geometry_lab-*.whl)
if (( ${#wheels[@]} != 1 )); then
  printf 'Expected exactly one Redraft wheel; found %s\n' "${#wheels[@]}" >&2
  exit 1
fi
sha256sum -- "${wheels[0]}"
"$python" -m pip --isolated --no-cache-dir install --disable-pip-version-check --no-index --no-deps "${wheels[0]}"

mkdir "$scratch/run"
cp "$repo/examples/synthetic-record.json" "$scratch/run/input.json"
cd "$scratch/run"
cli="$(dirname "$python")/redraft-geometry"
"$cli" analyze input.json > good.json 2> good.err
printf '%s' '{"incomplete":' > bad.json
status=0
"$cli" analyze bad.json > bad.out 2> bad.err || status=$?
if (( status != 2 )); then
  printf 'Malformed JSON: expected exit 2, got %s\n' "$status" >&2
  exit 1
fi

"$python" -I - <<'PY'
from importlib.metadata import distribution
import json
from pathlib import Path
import sysconfig
import redraft_geometry_lab

module = Path(redraft_geometry_lab.__file__).resolve()
site = Path(sysconfig.get_path("purelib")).resolve()
if not module.is_relative_to(site):
    raise SystemExit("Imported package is not from the installed environment")
installed = distribution("redraft-geometry-lab")
if module != Path(installed.locate_file("redraft_geometry_lab/__init__.py")).resolve():
    raise SystemExit("Imported module does not belong to the installed distribution")

result = json.loads(Path("good.json").read_text(encoding="utf-8"))
if (result.get("document_id"), result.get("units"), result.get("dimension")) != ("synthetic-path", 5, 3):
    raise SystemExit("Installed CLI returned an unexpected result for the synthetic fixture")
if Path("good.err").stat().st_size or Path("bad.out").stat().st_size:
    raise SystemExit("Unexpected CLI output stream")
error = json.loads(Path("bad.err").read_text(encoding="utf-8"))
if error != {"error": "JSONDecodeError", "message": "Unable to read valid local input."}:
    raise SystemExit("Installed CLI returned an unexpected malformed-input error")
print(f"Installed CLI receipt: {installed.version}, valid JSON and invalid-input exit verified outside checkout")
PY
