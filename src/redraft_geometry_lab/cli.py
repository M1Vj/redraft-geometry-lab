"""Local file-only CLI. No networking, model loading, or inference."""
import argparse
import json
import os
import stat
import sys
from .geometry import analyze, compare_spaces
from .evaluation import family_split, paired_family_bootstrap
from .plans import validate_plan, preservation_prompt
from .records import ValidationError

MAX_BYTES = 20 * 1024 * 1024

def _check_input(metadata):
    if not stat.S_ISREG(metadata.st_mode):
        raise ValidationError("input must be a regular file")
    if metadata.st_size > MAX_BYTES:
        raise ValidationError("input exceeds 20 MiB local limit")


def load(path):
    # Avoid opening devices and FIFOs. Recheck the actual descriptor because
    # the path may change between stat and open, and bound reads despite growth.
    _check_input(os.stat(path))

    def nonblocking_open(name, flags):
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOCTTY", 0))

    with open(path, "rb", opener=nonblocking_open) as handle:
        _check_input(os.fstat(handle.fileno()))
        data = handle.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValidationError("input exceeds 20 MiB local limit")
    def reject_constant(value):
        raise ValidationError(f"non-standard JSON constant: {value}")
    def unique_pairs(pairs):
        out = {}
        for k, v in pairs:
            if k in out: raise ValidationError("duplicate JSON key")
            out[k] = v
        return out
    text = data.decode("utf-8-sig")
    try:
        return json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_pairs)
    except (ValidationError, json.JSONDecodeError):
        raise
    except (ValueError, RecursionError) as exc:
        # Keep runtime conversion and nesting limits; report them as local input errors.
        raise ValidationError("input exceeds local JSON decoder limits") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("analyze", "split", "bootstrap", "validate-plan", "prompt"):
        sub.add_parser(name).add_argument("input")
    compare = sub.add_parser("compare")
    compare.add_argument("input"); compare.add_argument("other")
    args = parser.parse_args(argv)
    try:
        data = load(args.input)
        if args.command == "analyze": result = analyze(data)
        elif args.command == "compare": result = compare_spaces(data, load(args.other))
        elif args.command == "split": result = family_split(data)
        elif args.command == "bootstrap": result = paired_family_bootstrap(data)
        elif args.command == "validate-plan": result = validate_plan(data)
        else: result = {"prompt": preservation_prompt(data), "generated": False}
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValidationError, OSError, UnicodeError, json.JSONDecodeError) as exc:
        # Do not echo source contents, embeddings, account paths or arbitrary exceptions.
        print(json.dumps({"error": type(exc).__name__, "message": str(exc) if isinstance(exc, ValidationError) else "Unable to read valid local input."}), file=sys.stderr)
        return 2

if __name__ == "__main__":
    sys.exit(main())
