"""Prepare document-disjoint, labeled examples for the evidence selector."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from inspectai_rag.answer import candidate_sentences
from inspectai_rag.documents import read_pdf
from inspectai_rag.reranking import TOKEN


class Label(BaseModel):
    """A manually written question and its page and exact answer anchors."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str = Field(min_length=1)
    question: str = Field(min_length=1, max_length=800)
    page: int | None = Field(ge=1)
    anchors: list[str]

    @model_validator(mode="after")
    def check_reference(self) -> "Label":
        """Require complete references for positive labels."""
        if (self.page is None) != (not self.anchors) or any(
            not anchor.strip() for anchor in self.anchors
        ):
            raise ValueError("A positive label needs a page and nonempty anchors")
        return self


class Manual(BaseModel):
    """One versioned publisher PDF and its exclusive dataset split."""

    model_config = ConfigDict(extra="forbid")
    filename: str = Field(pattern=r"^[a-z0-9_-]+\.pdf$")
    url: str = Field(pattern=r"^https://")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    split: Literal["train", "validation"]
    questions: list[Label] = Field(min_length=1)


class Labels(BaseModel):
    """A frozen annotation manifest with explicitly excluded holdout PDFs."""

    model_config = ConfigDict(extra="forbid")
    held_out_pdf_sha256: list[str] = Field(min_length=1)
    manuals: list[Manual] = Field(min_length=2)

    @model_validator(mode="after")
    def check_disjoint(self) -> "Labels":
        """Enforce separation by source file identity and question ID."""
        hashes = [source.sha256 for source in self.manuals]
        ids = [label.id for source in self.manuals for label in source.questions]
        if len(hashes) != len(set(hashes)) or set(hashes) & set(
            self.held_out_pdf_sha256
        ):
            raise ValueError(
                "Training, validation, and holdout documents must be disjoint"
            )
        if len(ids) != len(set(ids)):
            raise ValueError("Question IDs must be unique")
        if {source.split for source in self.manuals} != {"train", "validation"}:
            raise ValueError("Both training and validation documents are required")
        return self


class SelectionExample(BaseModel):
    """One numbered candidate list with a known correct selection or abstention."""

    model_config = ConfigDict(extra="forbid")
    question_id: str
    document_id: str
    question: str
    excerpts: list[str] = Field(min_length=2, max_length=12)
    selection: int | None = Field(ge=1)

    @model_validator(mode="after")
    def check_selection(self) -> "SelectionExample":
        """Keep selections within the visible options."""
        if self.selection is not None and self.selection > len(self.excerpts):
            raise ValueError("Selection falls outside its candidate list")
        return self


def _matches(anchors: list[str], text: str) -> bool:
    return bool(anchors) and all(
        anchor.casefold() in text.casefold() for anchor in anchors
    )


def _examples(
    label: Label,
    document_id: str,
    excerpts: list[tuple[int, str]],
    rng: random.Random,
    *,
    augment: bool,
) -> list[SelectionExample]:
    gold = [
        text
        for page, text in excerpts
        if page == label.page and _matches(label.anchors, text)
    ]
    if label.page is not None and not gold:
        raise ValueError(
            f"No selectable reference sentence for {label.id} on page {label.page}"
        )
    query = set(TOKEN.findall(label.question.casefold()))
    negative_pool = {
        text: (
            len(query & set(TOKEN.findall(text.casefold()))),
            int(page == label.page),
        )
        for page, text in excerpts
        if not _matches(label.anchors, text)
    }
    ranked = sorted(negative_pool, key=negative_pool.__getitem__, reverse=True)
    if len(ranked) < 5:
        raise ValueError(f"Too few distractors for {label.id}")

    examples = []
    variants = range((2 if gold else 4) if augment else 1)
    for variant in variants:
        answer = gold[variant % len(gold)] if gold else None
        choices = ranked[:3] + rng.sample(ranked[3:12], k=2)
        if answer is not None:
            choices.append(answer)
        rng.shuffle(choices)
        examples.append(
            SelectionExample(
                question_id=label.id,
                document_id=document_id,
                question=label.question,
                excerpts=choices,
                selection=choices.index(answer) + 1 if answer is not None else None,
            )
        )
    return examples


def prepare(labels_path: Path, manuals_dir: Path, output: Path, seed: int) -> dict:
    """Prepare training examples locally and write an auditable dataset artifact."""
    annotations = labels_path.read_bytes()
    labels = Labels.model_validate_json(annotations)
    splits: dict[str, list[dict]] = {"train": [], "validation": []}
    rng = random.Random(seed)
    for source in labels.manuals:
        doc = read_pdf(manuals_dir / source.filename, max_bytes=20 * 2**20)
        if doc.id != source.sha256:
            raise ValueError(f"PDF checksum mismatch for {source.filename}")
        excerpts = [
            (page, excerpt)
            for page, text in doc.pages
            for excerpt in candidate_sentences(text)
            if len(excerpt) <= 420
        ]
        for label in source.questions:
            splits[source.split].extend(
                row.model_dump()
                for row in _examples(
                    label, doc.id, excerpts, rng, augment=source.split == "train"
                )
            )
    summary = {
        split: {
            "examples": len(rows),
            "answerable": sum(row["selection"] is not None for row in rows),
            "abstentions": sum(row["selection"] is None for row in rows),
            "documents": len({row["document_id"] for row in rows}),
        }
        for split, rows in splits.items()
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "labels_sha256": hashlib.sha256(annotations).hexdigest(),
                "held_out_pdf_sha256": labels.held_out_pdf_sha256,
                "seed": seed,
                "summary": summary,
                **splits,
            },
            stream,
            indent=2,
            ensure_ascii=False,
        )
        stream.write("\n")
    return summary


def main() -> None:
    """Build a local dataset from the pinned publisher PDFs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--manuals", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(
        json.dumps(prepare(args.labels, args.manuals, args.output, args.seed), indent=2)
    )


if __name__ == "__main__":
    main()
