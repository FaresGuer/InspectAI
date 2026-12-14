"""Compare Ollama evidence selectors by replaying a frozen manual benchmark."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from time import perf_counter

import httpx

from inspectai_rag.answer import InspectionContext, OllamaProvider, answer_from_evidence
from inspectai_rag.config import RagSettings
from inspectai_rag.index import Evidence


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _correct(reference: dict, answer: dict, document_id: str) -> bool:
    return reference["page"] is not None and any(
        citation["document_id"] == document_id
        and citation["page"] == reference["page"]
        and all(
            re.search(
                r"(?<!\w)" + re.escape(term) + r"(?!\w)", citation["excerpt"], re.I
            )
            for term in reference["expected"]
        )
        for citation in answer["citations"]
    )


def _summarize(rows: list[dict], field: str, document_id: str) -> dict:
    supported = [row for row in rows if row["reference"]["page"] is not None]
    unsupported = [row for row in rows if row["reference"]["page"] is None]
    return {
        "supported_questions": len(supported),
        "unsupported_questions": len(unsupported),
        "correct_cited_answers": sum(
            _correct(row["reference"], row[field], document_id) for row in supported
        ),
        "supported_abstentions": sum(row[field]["abstained"] for row in supported),
        "unsupported_abstentions": sum(
            row[field]["reason"] in {"no_relevant_sources", "insufficient_evidence"}
            for row in unsupported
        ),
        "invalid_selections": sum(
            row[field]["reason"] == "invalid_citations" for row in rows
        ),
    }


def compare(
    labels: Path, dataset: Path, run: Path, baseline: Path, model: str, output: Path
) -> dict:
    """Reuse the original recorded responses and replay its exact input passages."""
    data = _load_json(dataset)
    pin = hashlib.sha256(labels.read_bytes()).hexdigest()
    manifest = _load_json(labels)
    training = _load_json(run / "training.json")
    metrics = _load_json(baseline / "metrics.json")
    original = _load_json(baseline / "predictions.json")
    document_id = manifest["pdf_sha256"]
    if hashlib.sha256(dataset.read_bytes()).hexdigest() != training["dataset_sha256"]:
        raise ValueError("Training run and dataset do not match")
    if (
        document_id not in data["held_out_pdf_sha256"]
        or any(
            row["document_id"] == document_id
            for split in ("train", "validation")
            for row in data[split]
        )
        or metrics["pdf_sha256"] != document_id
        or metrics["questions_sha256"] != pin
        or [row["reference"] for row in original] != manifest["questions"]
    ):
        raise ValueError(
            "Baseline must cover the full labeled manual excluded from training"
        )
    if model == metrics["ollama_model"]:
        raise ValueError("Use a separate local model tag for the adapter")
    if output.exists():
        raise ValueError("Choose a new comparison output directory")
    settings = RagSettings()
    with httpx.Client(timeout=10, trust_env=False) as client:
        response = client.get(settings.ollama_base_url + "/api/tags")
        response.raise_for_status()
        tags = {item["name"]: item for item in response.json()["models"]}
        templates = []
        for tag in (metrics["ollama_model"], model):
            shown = client.post(
                settings.ollama_base_url + "/api/show", json={"model": tag}
            )
            shown.raise_for_status()
            templates.append(shown.json()["template"].strip())
    original_tag, candidate_tag = tags[metrics["ollama_model"]], tags[model]
    if original_tag["digest"] != metrics["ollama_digest"]:
        raise ValueError(
            "The local baseline model differs from the recorded model revision"
        )
    original_quantization = original_tag["details"]["quantization_level"]
    candidate_quantization = candidate_tag["details"]["quantization_level"]
    if original_quantization != candidate_quantization:
        raise ValueError("Use the same Ollama quantization for both models")
    if not templates[0] or templates[0] != templates[1]:
        raise ValueError("Use the original Ollama chat template for the adapter model")

    provider = OllamaProvider(
        settings.ollama_base_url,
        model,
        settings.ollama_timeout_seconds,
        num_gpu=metrics["ollama_num_gpu"],
    )
    rows = []
    for row in original:
        reference = row["reference"]
        retrieved = [Evidence(**item) for item in row["retrieved"]]
        if any(item.document_id != document_id for item in retrieved):
            raise ValueError("A frozen passage belongs to a different manual")
        started = perf_counter()
        adapted = answer_from_evidence(
            reference["question"], InspectionContext(), retrieved, provider
        ).model_dump()
        rows.append(
            {
                "reference": reference,
                "retrieved_chunk_ids": [item.chunk_id for item in retrieved],
                "base": row["answer"],
                "adapted": adapted,
                "adapted_generation_ms": 1000 * (perf_counter() - started),
            }
        )
        pages = [item["page"] for item in adapted["citations"]]
        print(
            f"{reference['id']}: pages={pages} "
            f"correct={_correct(reference, adapted, document_id)} "
            f"abstained={adapted['abstained']} reason={adapted['reason']}",
            flush=True,
        )
    report = {
        "manual_sha256": document_id,
        "questions_sha256": pin,
        "frozen_predictions_sha256": hashlib.sha256(
            (baseline / "predictions.json").read_bytes()
        ).hexdigest(),
        "quantization": original_quantization,
        "chat_template_sha256": hashlib.sha256(
            templates[0].encode("utf-8")
        ).hexdigest(),
        "base_model": original_tag["name"],
        "base_digest": original_tag["digest"],
        "adapted_model": candidate_tag["name"],
        "adapted_digest": candidate_tag["digest"],
        "base": _summarize(rows, "base", document_id),
        "adapted": _summarize(rows, "adapted", document_id),
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, data_to_write in (("metrics.json", report), ("predictions.json", rows)):
        (output / name).write_text(
            json.dumps(data_to_write, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return report


def main() -> None:
    """Run a paired comparison on exact passages retrieved before fine-tuning."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("labels", "dataset", "run", "baseline", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    print(json.dumps(compare(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
