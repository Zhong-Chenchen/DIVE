"""Minimal local-manifest reader and answer scoring (no Hub, no datasets).

Manifest schema (tolerant)
--------------------------
Top level: a JSON list, or an object with one of ``samples`` / ``data`` /
``items`` / ``records`` / ``examples`` as a list.  Each sample accepts:

* image:    ``image`` | ``image_path`` | ``img``
* question: ``question`` | ``query`` | ``prompt``
* answers:  ``answers`` | ``answer`` | ``gt_answers`` (str or list of str)

Relative image paths are resolved against the manifest's parent directory;
absolute paths are used as-is.

Scoring
-------
Primary input is TextVQA-style **JSONL** (one JSON object per line); a JSON
array (or an object with ``samples`` / ``data`` / ``items``) is also accepted.
``answers`` keeps order and duplicates exactly as annotated.

Scoring
-------
``textvqa`` (default): reuses the repository's
``llava.eval.m4c_evaluator.TextVQAAccuracyEvaluator`` (EvalAI normalisation +
10-annotator leave-one-out consensus, scores 0/0.3/0.6/0.9/1).
``exact``   : normalised equality against the first reference answer.
``lenient`` : normalised equality against *any* reference answer.
Empty predictions / empty references score as incorrect (never raise).
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

IMAGE_KEYS = ("image", "image_path", "img")
QUESTION_KEYS = ("question", "query", "prompt")
ANSWER_KEYS = ("answers", "answer", "gt_answers")
LIST_KEYS = ("samples", "data", "items", "records", "examples")
SCORING_MODES = ("textvqa", "exact", "lenient")
DEFAULT_SCORING = "textvqa"

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+", re.UNICODE)


@dataclass
class ManifestSample:
    index: int
    image_path: Path
    question: str
    answers: List[str]
    question_id: Optional[int] = None
    image_id: Optional[str] = None
    set_name: Optional[str] = None
    raw: dict = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict:
        return {
            "index": int(self.index),
            "image_path": str(self.image_path),
            "question": self.question,
            "answers": list(self.answers),
            "question_id": self.question_id,
            "image_id": self.image_id,
            "set_name": self.set_name,
        }


def normalize_answer(text) -> str:
    """Lowercase, strip punctuation, collapse whitespace (Unicode NFKC)."""
    if text is None:
        return ""
    value = unicodedata.normalize("NFKC", str(text)).lower()
    value = _PUNCT_RE.sub(" ", value)
    value = _WS_RE.sub(" ", value).strip()
    return value


def _as_answer_list(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        answers = []
        for item in value:
            if item is None:
                answers.append("")
            elif isinstance(item, str):
                answers.append(item)
            else:
                answers.append(str(item))
        return answers
    return [str(value)]


def _first_present(item: dict, keys: Sequence[str]):
    for key in keys:
        if key in item and item[key] is not None:
            return key, item[key]
    return None, None


def _resolve_image(
    value, base_dir: Path, image_root: Optional[Union[str, Path]] = None
) -> Path:
    path = Path(str(value)).expanduser()
    if image_root is not None:
        root = Path(str(image_root)).expanduser().resolve()
        # Absolute manifest paths (the 209 case) keep only their basename under
        # the override root; relative paths keep their relative structure.
        path = root / (path.name if path.is_absolute() else path)
    elif not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _read_manifest_payload(path: Path):
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError("cannot read manifest: {}".format(exc))
    stripped = text.strip()
    if not stripped:
        return []
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        # Primary path: JSONL, one JSON object per non-empty line.
        items = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "manifest JSONL line {} is not valid JSON: {}".format(lineno, exc)
                )
        return items


def _manifest_items(payload) -> list:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in LIST_KEYS:
            value = payload.get(key)
            if isinstance(value, list):
                return value
        if any(key in payload for key in IMAGE_KEYS):
            return [payload]
    raise ValueError(
        "manifest must be a JSON list, or an object with a list under one of {}".format(
            ", ".join(LIST_KEYS)
        )
    )


def load_manifest(
    manifest_path: Union[str, Path],
    limit: Optional[int] = None,
    image_root: Optional[Union[str, Path]] = None,
) -> List[ManifestSample]:
    """Load a JSONL/JSON manifest, applying ``limit`` after validation.

    ``image_root`` overrides the image directory: relative image fields are
    joined to it, absolute fields contribute only their basename.
    """
    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise ValueError("manifest file not found: {}".format(path))
    payload = _read_manifest_payload(path)
    items = _manifest_items(payload)

    if limit is not None:
        limit = int(limit)
        if limit < 0:
            raise ValueError("limit must be non-negative or omitted")
        items = items[:limit]

    base_dir = path.parent
    samples: List[ManifestSample] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError("manifest sample {} is not an object".format(index))
        image_key, image_value = _first_present(item, IMAGE_KEYS)
        if image_value is None:
            raise ValueError(
                "manifest sample {} has no image field (expected one of {})".format(
                    index, ", ".join(IMAGE_KEYS)
                )
            )
        _question_key, question_value = _first_present(item, QUESTION_KEYS)
        _answer_key, answer_value = _first_present(item, ANSWER_KEYS)
        question_id = item.get("question_id")
        if question_id is not None:
            try:
                question_id = int(question_id)
            except (TypeError, ValueError):
                raise ValueError(
                    "manifest sample {} has non-integer question_id {!r}".format(
                        index, item.get("question_id")
                    )
                )
        image_id = item.get("image_id")
        set_name = item.get("set_name")
        samples.append(
            ManifestSample(
                index=index,
                image_path=_resolve_image(image_value, base_dir, image_root),
                question="" if question_value is None else str(question_value),
                answers=_as_answer_list(answer_value),
                question_id=question_id,
                image_id=None if image_id is None else str(image_id),
                set_name=None if set_name is None else str(set_name),
                raw=item,
            )
        )
    return samples


def _textvqa_evaluator():
    from llava.eval.m4c_evaluator import TextVQAAccuracyEvaluator

    return TextVQAAccuracyEvaluator()


def textvqa_score(prediction, answers: Sequence[str]) -> float:
    """TextVQA soft score using the repository's TextVQAAccuracyEvaluator.

    The real manifest carries exactly 10 answers.  Shorter lists (hand-made
    smoke manifests) fall back to the same EvalAI/leave-one-out formula
    without the evaluator's ``len == 10`` assertion, so smoke runs never crash.
    """
    raw_answers = [str(a) for a in _as_answer_list(answers)]
    if not raw_answers:
        return 0.0
    try:
        evaluator = _textvqa_evaluator()
        processor = evaluator.answer_processor
        if len(raw_answers) == 10:
            unique_scores = evaluator._compute_answer_scores(raw_answers)
        else:
            processed = [processor(answer) for answer in raw_answers]
            indexed = list(enumerate(processed))
            unique_scores = {}
            for unique in set(processed):
                accs = []
                for gt in indexed:
                    other_answers = [item for item in indexed if item != gt]
                    matching = [item for item in other_answers if item[1] == unique]
                    accs.append(min(1.0, float(len(matching)) / 3.0))
                unique_scores[unique] = sum(accs) / len(accs)
    except Exception:
        # Never let a smoke run die on a malformed annotation list.
        return 0.0
    prediction_norm = processor("" if prediction is None else str(prediction))
    return float(unique_scores.get(prediction_norm, 0.0))


def score_answer(
    prediction,
    answers: Union[None, str, Sequence[str]],
    mode: str = DEFAULT_SCORING,
):
    """Score one prediction (float for ``textvqa``, bool for exact/lenient)."""
    mode = str(mode).lower()
    if mode not in SCORING_MODES:
        raise ValueError("scoring mode must be one of {}, got {!r}".format(SCORING_MODES, mode))
    raw_answers = _as_answer_list(answers)
    if mode == "textvqa":
        return textvqa_score(prediction, raw_answers)
    references = [normalize_answer(a) for a in raw_answers]
    references = [ref for ref in references if ref]
    if not references:
        return False
    prediction_norm = normalize_answer(prediction)
    if not prediction_norm:
        return False
    if mode == "exact":
        return prediction_norm == references[0]
    return any(prediction_norm == ref for ref in references)


def accuracy(
    predictions: Sequence,
    samples_or_answers: Sequence,
    mode: str = "exact",
) -> Dict[str, Union[float, int]]:
    """Accuracy over paired predictions and samples/answer-lists.

    ``samples_or_answers`` may be ``ManifestSample`` objects or raw answer
    values (str / list).  Mismatched or empty inputs return accuracy 0.0
    instead of raising.
    """
    if predictions is None:
        predictions = []
    predictions = list(predictions)
    references = list(samples_or_answers or [])
    if len(predictions) != len(references):
        raise ValueError(
            "predictions ({}) and references ({}) must have the same length".format(
                len(predictions), len(references)
            )
        )
    total_score = 0.0
    perfect = 0
    for prediction, reference in zip(predictions, references):
        answers = reference.answers if isinstance(reference, ManifestSample) else reference
        score = float(score_answer(prediction, answers, mode=mode))
        total_score += score
        perfect += int(score >= 1.0)
    total = len(predictions)
    return {
        "accuracy": float(total_score) / float(total) if total else 0.0,
        "correct": int(perfect),
        "total": int(total),
    }


def _load_predictions(path: Union[str, Path]) -> List:
    text = Path(path).expanduser().read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        payload = json.loads(stripped)
        return payload if isinstance(payload, list) else []
    predictions = []
    for line in stripped.splitlines():
        line = line.strip()
        if line:
            predictions.append(json.loads(line))
    return predictions


def _prediction_value(entry) -> str:
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict):
        for key in ("prediction", "answer", "response", "text"):
            if key in entry:
                return "" if entry[key] is None else str(entry[key])
    return ""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read a local manifest and optionally score predictions (offline only)"
    )
    parser.add_argument("--manifest", required=True, help="local manifest JSON path")
    parser.add_argument("--limit", type=int, default=None, help="only read the first N samples")
    parser.add_argument(
        "--mode", "--scoring", dest="mode", default=DEFAULT_SCORING,
        choices=list(SCORING_MODES),
    )
    parser.add_argument("--image-root", default="", help="override image directory/prefix")
    parser.add_argument("--predictions", default="", help="optional JSON/JSONL predictions")
    parser.add_argument("--output", default="", help="optional JSON output path")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    samples = load_manifest(
        args.manifest,
        limit=args.limit,
        image_root=args.image_root or None,
    )
    payload: Dict[str, object] = {
        "manifest": str(Path(args.manifest).expanduser().resolve()),
        "limit": args.limit,
        "image_root": args.image_root or None,
        "samples_loaded": len(samples),
        "samples": [sample.to_dict() for sample in samples],
    }
    if args.predictions:
        entries = _load_predictions(args.predictions)
        predictions = [_prediction_value(entry) for entry in entries]
        payload["scoring"] = args.mode
        payload.update(accuracy(predictions, samples, mode=args.mode))
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
    print(text)
    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
