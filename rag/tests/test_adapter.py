"""Regression tests for document splits and the frozen LoRA objective."""

import json

import pytest

pytest.importorskip("pymupdf")
pytest.importorskip("qdrant_client")

from inspectai_rag.adapter_data import Labels  # noqa: E402
from inspectai_rag.adapter_evaluation import _summarize  # noqa: E402


def test_annotation_manifest_excludes_the_reserved_manual():
    question = {
        "id": "training",
        "question": "Which connector?",
        "page": 1,
        "anchors": ["USB"],
    }
    train = {
        "filename": "training.pdf",
        "url": "https://example.org/training.pdf",
        "sha256": "a" * 64,
        "split": "train",
        "questions": [question],
    }
    validation = {
        **train,
        "filename": "validation.pdf",
        "sha256": "b" * 64,
        "split": "validation",
        "questions": [{**question, "id": "validation"}],
    }
    manifest = {"held_out_pdf_sha256": ["c" * 64], "manuals": [train, validation]}
    assert len(Labels.model_validate_json(json.dumps(manifest)).manuals) == 2
    manifest["held_out_pdf_sha256"] = [validation["sha256"]]
    with pytest.raises(ValueError, match="must be disjoint"):
        Labels.model_validate(manifest)


def test_failed_citation_validation_is_not_a_correct_abstention():
    rows = [
        {
            "reference": {"page": None, "expected": []},
            "answer": {
                "reason": "invalid_citations",
                "abstained": True,
                "citations": [],
            },
        },
        {
            "reference": {"page": None, "expected": []},
            "answer": {
                "reason": "insufficient_evidence",
                "abstained": True,
                "citations": [],
            },
        },
        {
            "reference": {"page": 2, "expected": ["UART", "USB"]},
            "answer": {
                "reason": None,
                "abstained": False,
                "citations": [
                    {
                        "page": 2,
                        "document_id": "manual",
                        "excerpt": "UART and USB are supported.",
                    }
                ],
            },
        },
    ]
    result = _summarize(rows, "answer", "manual")
    assert result["correct_cited_answers"] == 1
    assert result["unsupported_abstentions"] == 1
    assert result["invalid_selections"] == 1


def test_tiny_qwen_adapter_updates_only_lora_parameters():
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from inspectai_rag.adapter_training import (
        EncodedExample,
        attach_adapter,
        completion_loss,
    )

    torch.manual_seed(42)
    model = attach_adapter(
        Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
            )
        )
    )
    saved = {name: value.detach().clone() for name, value in model.named_parameters()}
    row = EncodedExample([1, 2, 3, 4, 5], 3)
    optimizer = torch.optim.AdamW(
        param for param in model.parameters() if param.requires_grad
    )
    loss = completion_loss(model, row, torch.device("cpu"))
    assert loss.isfinite()
    loss.backward()
    optimizer.step()
    differences = [
        name
        for name, value in model.named_parameters()
        if not torch.equal(value, saved[name])
    ]
    assert differences and all(".lora_" in name for name in differences)
