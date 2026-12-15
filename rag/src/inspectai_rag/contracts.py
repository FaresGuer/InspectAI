"""Public RAG contracts independent of inference and indexing dependencies."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

SourceKind = Literal["technical", "synthetic"]
ABSTENTION = "The available documents do not provide enough evidence to answer."
Observation = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)
]


class InspectionContext(BaseModel):
    """Observed inspection findings, kept separate from document evidence."""

    model_config = ConfigDict(extra="forbid")
    board: str = Field("", max_length=120)
    observations: list[Observation] = Field(default_factory=list, max_length=5)


class Citation(BaseModel):
    """A server-resolved PDF citation with the exact supporting excerpt."""

    chunk_id: str
    document_id: str
    document_name: str
    page: int
    excerpt: str
    provenance: str
    source_kind: SourceKind


class GroundedAnswer(BaseModel):
    """Separate inspection observations and cited document evidence."""

    answer: str
    abstained: bool
    reason: (
        Literal[
            "no_relevant_sources",
            "insufficient_evidence",
            "invalid_citations",
            "unverified_evidence",
            "invalid_verification",
        ]
        | None
    ) = None
    observations: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
