import json
import os
import subprocess
import sys

import pytest

from weave.local_manifest import (
    ManifestSample,
    accuracy,
    load_manifest,
    main,
    normalize_answer,
    score_answer,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO_ROOT, "scripts", "run_local_manifest.py")


def _write_images(base):
    images = base / "images"
    images.mkdir()
    for name in ("a.png", "b.png", "c.png"):
        (images / name).write_bytes(b"not-a-real-png")
    return images


def test_alias_combinations_and_relative_paths(tmp_path):
    images = _write_images(tmp_path)
    manifest = {
        "samples": [
            {
                "image": str(images / "a.png"),
                "question": "Q1",
                "answers": ["Yes.", "no"],
            },
            {
                "image_path": "images/b.png",
                "query": "Q2",
                "answer": "blue",
            },
            {
                "img": "images/c.png",
                "prompt": "Q3",
                "gt_answers": ["x", "y"],
            },
        ]
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))

    samples = load_manifest(path)
    assert len(samples) == 3
    assert samples[0].image_path == (images / "a.png").resolve()
    assert samples[0].question == "Q1"
    assert samples[0].answers == ["Yes.", "no"]
    assert samples[1].image_path == (images / "b.png").resolve()
    assert samples[1].question == "Q2"
    assert samples[1].answers == ["blue"]
    assert samples[2].image_path == (images / "c.png").resolve()
    assert samples[2].question == "Q3"
    assert samples[2].answers == ["x", "y"]


def test_top_level_list_and_limit(tmp_path):
    images = _write_images(tmp_path)
    manifest = [
        {"image": "images/a.png", "question": "a", "answer": "1"},
        {"image": "images/b.png", "question": "b", "answer": "2"},
        {"image": "images/c.png", "question": "c", "answer": "3"},
    ]
    path = tmp_path / "list.json"
    path.write_text(json.dumps(manifest))

    assert len(load_manifest(path)) == 3
    assert len(load_manifest(path, limit=2)) == 2
    assert load_manifest(path, limit=0) == []
    with pytest.raises(ValueError):
        load_manifest(path, limit=-1)


def test_answer_normalization_and_scoring_modes():
    assert normalize_answer("  Yes!!  ") == "yes"
    assert normalize_answer("A  B\nC") == "a b c"
    assert score_answer("Yes.", ["yes"], mode="exact") is True
    assert score_answer(" YES ", ["no", "yes"], mode="exact") is False
    assert score_answer(" YES ", ["no", "yes"], mode="lenient") is True
    assert score_answer("blue", ["red", "green"], mode="lenient") is False
    with pytest.raises(ValueError):
        score_answer("x", ["x"], mode="bogus")


def test_empty_answers_and_empty_predictions_do_not_crash():
    for answers in (None, [], [""], ["", "   "]):
        assert score_answer("", answers, mode="exact") is False
        assert score_answer("anything", answers, mode="lenient") is False
    samples = [
        ManifestSample(0, __import__("pathlib").Path("a.png"), "", ["yes"]),
        ManifestSample(1, __import__("pathlib").Path("b.png"), "", []),
    ]
    report = accuracy(["yes", ""], samples, mode="lenient")
    assert report == {"accuracy": 0.5, "correct": 1, "total": 2}
    assert accuracy([], [], mode="exact") == {
        "accuracy": 0.0,
        "correct": 0,
        "total": 0,
    }


def test_manifest_cli_limit_and_prediction_scoring(tmp_path, capsys):
    images = _write_images(tmp_path)
    manifest = [
        {"image": "images/a.png", "question": "a", "answer": "yes"},
        {"image": "images/b.png", "question": "b", "answer": "no"},
        {"image": "images/c.png", "question": "c", "answer": "maybe"},
    ]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    predictions = tmp_path / "preds.jsonl"
    predictions.write_text(
        "\n".join(
            [
                json.dumps({"prediction": "YES!"}),
                json.dumps({"prediction": "no"}),
            ]
        )
    )

    assert main(["--manifest", str(path), "--limit", "2"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["samples_loaded"] == 2
    assert payload["limit"] == 2

    assert (
        main(
            [
                "--manifest",
                str(path),
                "--limit",
                "2",
                "--predictions",
                str(predictions),
                "--mode",
                "exact",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["samples_loaded"] == 2
    assert payload["accuracy"] == 1.0
    assert payload["correct"] == 2


def test_malformed_manifest_errors(tmp_path):
    with pytest.raises(ValueError):
        load_manifest(tmp_path / "missing.json")

    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ValueError):
        load_manifest(bad)

    no_image = tmp_path / "no_image.json"
    no_image.write_text(json.dumps([{"question": "q", "answer": "a"}]))
    with pytest.raises(ValueError):
        load_manifest(no_image)

    wrong_top = tmp_path / "wrong_top.json"
    wrong_top.write_text(json.dumps({"foo": []}))
    with pytest.raises(ValueError):
        load_manifest(wrong_top)


def test_run_local_manifest_dry_run(tmp_path):
    images = _write_images(tmp_path)
    manifest = {
        "samples": [
            {"image": "images/a.png", "question": "q1", "answer": "yes"},
            {"image_path": "images/b.png", "query": "q2", "answers": ["no"]},
            {"img": "images/c.png", "prompt": "q3", "gt_answers": ["maybe"]},
        ]
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    completed = subprocess.run(
        [
            sys.executable,
            SCRIPT,
            "--manifest",
            str(path),
            "--limit",
            "2",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["dry_run"] is True
    assert payload["passed"] is True
    assert payload["samples_evaluated"] == 2
    assert payload["checks"]["samples_loaded"] == 2
    assert payload["checks"]["planned_weave"]["retained_tokens"] <= payload["args"]["budget"]


def test_run_local_manifest_dry_run_image_root(tmp_path):
    images = _write_images(tmp_path)
    manifest = [
        {
            "image": "/data/zhongchen/Data/item36/003a.jpg",
            "question": "q",
            "answers": ["yes"] * 10,
            "question_id": 1,
            "image_id": "003a",
        }
    ]
    path = tmp_path / "manifest.jsonl"
    path.write_text(json.dumps(manifest[0]))
    # Put the real file under an override root with the same basename.
    (images / "003a.jpg").write_bytes(b"x")
    completed = subprocess.run(
        [
            sys.executable,
            SCRIPT,
            "--manifest",
            str(path),
            "--image-root",
            str(images),
            "--limit",
            "1",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["samples_evaluated"] == 1
    assert payload["args"]["image_root"] == str(images)


def test_run_local_manifest_dry_run_rejects_missing_images(tmp_path):
    manifest = [{"image": "missing.png", "question": "q", "answer": "a"}]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    completed = subprocess.run(
        [sys.executable, SCRIPT, "--manifest", str(path), "--dry-run"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0
    assert "missing image" in completed.stderr


def test_jsonl_real_textvqa_schema_preserves_duplicates(tmp_path):
    records = [
        {
            "question_id": 34602,
            "image_id": "003a8ae2ef43b901",
            "question": "what is the brand of this camera?",
            "answers": ["nous les gosses", "dakota", "dakota", "nikon", "nikon"],
            "set_name": "val",
            "image": "/data/zhongchen/Data/item36-20261130/textvqa-smoke/images/003a8ae2ef43b901.jpg",
            "image_size": [1024, 664],
        },
        {
            "question_id": 34603,
            "image_id": "abc123",
            "question": "q2",
            "answers": ["x"],
            "set_name": "val",
            "image": "/data/other/abc123.jpg",
        },
    ]
    path = tmp_path / "manifest.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n")

    samples = load_manifest(path)
    assert len(samples) == 2
    assert samples[0].question_id == 34602
    assert isinstance(samples[0].question_id, int)
    assert samples[0].image_id == "003a8ae2ef43b901"
    assert isinstance(samples[0].image_id, str)
    assert samples[0].set_name == "val"
    # Order and duplicates must survive verbatim.
    assert samples[0].answers == ["nous les gosses", "dakota", "dakota", "nikon", "nikon"]
    assert samples[0].image_path.name == "003a8ae2ef43b901.jpg"


def test_image_root_override_for_absolute_and_relative_images(tmp_path):
    records = [
        {"image": "/data/zhongchen/Data/x/images/a.jpg", "question": "q1", "answer": "a"},
        {"image": "images/b.jpg", "question": "q2", "answer": "b"},
    ]
    path = tmp_path / "manifest.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records))
    override = tmp_path / "copied" / "images"
    override.mkdir(parents=True)

    samples = load_manifest(path, image_root=override)
    assert samples[0].image_path == (override / "a.jpg").resolve()
    assert samples[1].image_path == (override / "images" / "b.jpg").resolve()


def test_textvqa_evaluator_score_paths():
    # 10 annotators; score depends on how many annotators agree with the prediction.
    for count, expected in ((4, 1.0), (3, 0.9), (2, 0.6), (1, 0.3), (0, 0.0)):
        answers = ["A"] * count + ["B"] * (10 - count)
        assert score_answer("a", answers, mode="textvqa") == pytest.approx(expected)
    # Duplicates are meaningful: 3 vs 4 agreeing annotators must differ.
    assert score_answer("a", ["A"] * 3 + ["B"] * 7, mode="textvqa") == pytest.approx(0.9)
    assert score_answer("a", ["A"] * 4 + ["B"] * 6, mode="textvqa") == pytest.approx(1.0)
