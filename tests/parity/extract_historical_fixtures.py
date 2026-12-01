"""Extract golden DIVE fixtures from a reference DIVE(TRACE35) implementation.

This script is normally pointed at a checkout of the historical DART tree that
contains ``llava/model/language_model/trace/dive.py``; it imports that class and
records the retained indices it produces for the synthetic inputs defined in
``dive_parity_common.py``. Pointing it at this repository's
``llava.model.language_model.dive.dive`` re-checks parity against the committed
fixtures.

The reference tree is never modified. No absolute host path is written into the
fixture: provenance is recorded as the implementation module name plus SHA-256
digests of the reference source files that define the paper path.

Examples::

    # From a directory where the reference tree is importable, e.g.
    #   PYTHONPATH=/path/to/TokenPruning:/path/to/TokenPruning/DART
    python tests/parity/extract_historical_fixtures.py \
        --impl llava.model.language_model.trace.dive \
        --out tests/parity/fixtures/dive_historical_fixtures.json

    # Portable variant: pass the reference tree root explicitly.
    python tests/parity/extract_historical_fixtures.py \
        --impl-root /path/to/reference/tree \
        --impl llava.model.language_model.trace.dive

Set ``--cwd`` to the reference tree root if its own imports need it as the
working directory.
"""

import argparse
import hashlib
import importlib
import json
import os
import platform
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    # Keep this script's own directory first so it never shadows the
    # implementation under test (the reference tree also exposes ``llava``).
    sys.path.insert(0, _HERE)

import dive_parity_common as common  # noqa: E402

# Source files that define the historical DIVE(TRACE35) paper path. Missing
# entries are simply not recorded (other trees may lay them out differently).
_PROVENANCE_FILES = (
    "dive.py",
    "trace35.py",
    "trace33.py",
    "trace31.py",
    "trace26.py",
    "trace25.py",
    "trace24.py",
    "trace22.py",
    "trace15.py",
    "trace10.py",
    "utils.py",
)


def _load(impl_module):
    module = importlib.import_module(impl_module)
    package = impl_module.rsplit(".", 1)[0]
    config_module = importlib.import_module(
        package.rsplit(".", 1)[0] + ".configuration_llama"
    )
    return module.DIVE, config_module.LlamaConfig


def _source_digests(impl_module):
    module_file = sys.modules[impl_module].__file__
    directory = os.path.dirname(os.path.abspath(module_file))
    digests = {}
    for name in _PROVENANCE_FILES:
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            continue
        with open(path, "rb") as handle:
            digests[name] = hashlib.sha256(handle.read()).hexdigest()
    return digests


def _tiny_config(config_cls):
    return config_cls(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=4096,
    )


def run_select_case(model, config_cls, spec):
    state = common.make_fixture_state(spec)
    config = _tiny_config(config_cls)
    common.attach_config(
        config,
        common.make_dive_config(spec),
        text_length=int(spec["prefix"]) + int(spec["text_suffix"]),
        config_attr=("DIVE_config", "DART_config"),
    )
    selected = model._select_tokens(config, state)
    return [int(x) for x in selected.tolist()]


def run_halo_case(model, spec):
    (
        retained_local,
        selected_order,
        task_align,
        support,
        img_len,
        keep_count,
    ) = common.make_halo_inputs(spec)
    repaired, swaps, gate_open, support_value = model._semantic_halo_repair(
        retained_local, selected_order, task_align, support, img_len, keep_count
    )
    return {
        "retained": [int(x) for x in repaired.tolist()],
        "swaps": int(swaps),
        "gate_open": bool(gate_open),
        "support": float(support_value),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--impl", default="llava.model.language_model.trace.dive", help="DIVE module path"
    )
    parser.add_argument(
        "--impl-root",
        default=os.environ.get("DIVE_REFERENCE_ROOT"),
        help="directory prepended to sys.path (or set DIVE_REFERENCE_ROOT)",
    )
    parser.add_argument(
        "--cwd", default=None, help="chdir here before importing (reference tree root)"
    )
    parser.add_argument(
        "--out", default="tests/parity/fixtures/dive_historical_fixtures.json"
    )
    args = parser.parse_args()

    if args.impl_root:
        sys.path.insert(0, os.path.abspath(args.impl_root))
    if args.cwd:
        os.chdir(args.cwd)

    dive_cls, config_cls = _load(args.impl)
    model = dive_cls(_tiny_config(config_cls))
    model.eval()

    import torch  # imported after --impl-root so the reference env is used

    payload = {
        "meta": {
            "impl_module": args.impl,
            "impl_class": dive_cls.__name__,
            "class_mro": [c.__name__ for c in dive_cls.__mro__ if c.__name__ != "object"],
            "source_sha256": _source_digests(args.impl),
            "torch": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "input_family": "tests/parity/dive_parity_common.py (axis-basis, separated ramp)",
            "note": (
                "Selected indices produced by the reference DIVE(TRACE35) implementation "
                "for the synthetic inputs in tests/parity/dive_parity_common.py. "
                "Recorded host fields are provenance only; the inputs are designed so the "
                "result is reproducible across platforms."
            ),
        },
        "select": {},
        "halo": {},
    }

    for name, spec in common.SELECT_CASES.items():
        payload["select"][name] = {
            "spec": dict(spec),
            "selected": run_select_case(model, config_cls, spec),
        }
        print(
            f"select {name}: {len(payload['select'][name]['selected'])} tokens",
            file=sys.stderr,
        )

    for name, spec in common.HALO_CASES.items():
        payload["halo"][name] = {"spec": dict(spec), **run_halo_case(model, spec)}
        print(f"halo {name}: swaps={payload['halo'][name]['swaps']}", file=sys.stderr)

    out_path = args.out
    if os.path.dirname(out_path):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1, sort_keys=True)
        handle.write("\n")
    print(f"wrote {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
