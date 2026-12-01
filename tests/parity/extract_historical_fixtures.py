"""Extract golden DIVE fixtures from the historical DART implementation.

Run this only on a machine that has the historical tree
(``/home/anxiao/zhongchen/TokenPruning/DART``) plus its environment; it imports
the historical ``DIVE(TRACE35)`` class and records the retained indices it
produces for the synthetic inputs defined in ``dive_parity_common.py``.

Example (on the historical host)::

    PYTHONPATH=/path/to/TokenPruning:/path/to/TokenPruning/DART \\
    python tests/parity/extract_historical_fixtures.py \\
        --impl llava.model.language_model.trace.dive \\
        --out tests/parity/fixtures/dive_historical_fixtures.json

The historical class reads ``config.DART_config``; this script sets both
``DART_config`` and ``DIVE_config`` to the same dict so the same script also
works against this repository's ``llava.model.language_model.dive.dive``
implementation (useful to sanity-check that the local path reproduces the
fixtures).
"""

import argparse
import importlib
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    # Keep this script's own directory first so it never shadows the
    # implementation under test (the historical tree also exposes ``llava``).
    sys.path.insert(0, _HERE)

import dive_parity_common as common  # noqa: E402


def _load(impl_module):
    module = importlib.import_module(impl_module)
    config_module = importlib.import_module(
        impl_module.rsplit(".", 1)[0].rsplit(".", 1)[0] + ".configuration_llama"
    )
    return module.DIVE, config_module.LlamaConfig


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


def build_model(dive_cls, config_cls):
    config = _tiny_config(config_cls)
    model = dive_cls(config)
    model.eval()
    return model, _tiny_config(config_cls)


def run_select_case(model, config_cls, spec):
    state = common.make_state(spec)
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", default="llava.model.language_model.trace.dive")
    parser.add_argument(
        "--out", default="tests/parity/fixtures/dive_historical_fixtures.json"
    )
    args = parser.parse_args()

    dive_cls, config_cls = _load(args.impl)
    model, cfg = build_model(dive_cls, config_cls)
    impl_file = sys.modules[args.impl].__file__

    payload = {
        "meta": {
            "impl_module": args.impl,
            "impl_file": impl_file,
            "impl_class": dive_cls.__name__,
            "class_mro": [c.__name__ for c in dive_cls.__mro__ if c.__name__ != "object"],
            "torch": __import__("torch").__version__,
            "note": (
                "Selected indices produced by the historical DIVE(TRACE35) implementation "
                "for the synthetic inputs in tests/parity/dive_parity_common.py."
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
        print(f"select {name}: {len(payload['select'][name]['selected'])} tokens", file=sys.stderr)

    for name, spec in common.HALO_CASES.items():
        payload["halo"][name] = {"spec": dict(spec), **run_halo_case(model, spec)}
        print(
            f"halo {name}: swaps={payload['halo'][name]['swaps']}",
            file=sys.stderr,
        )

    out_path = args.out
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1, sort_keys=True)
        handle.write("\n")
    print(f"wrote {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
