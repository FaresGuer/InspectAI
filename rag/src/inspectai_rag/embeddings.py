"""Offline Sentence Transformers embeddings and their tokenizer contract."""

import hashlib
from pathlib import Path
from typing import Protocol

from inspectai_rag.documents import TextTokenizer

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(TextTokenizer, Protocol):
    """A versioned dense encoder with a bounded sequence length."""

    dimension: int
    sequence_limit: int
    special_tokens: int
    identity: str

    def passages(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch of document passages."""
        ...

    def query(self, text: str) -> list[float]:
        """Encode a retrieval query."""
        ...


class SentenceEmbedder:
    """Embed locally without fetching model files or running remote model code."""

    def __init__(self, directory: Path, device: str, model_name: str) -> None:
        weights = directory / "model.safetensors"
        if not weights.is_file():
            raise ValueError(f"Local embedding weights are missing: {weights}")
        from sentence_transformers import SentenceTransformer

        digest = hashlib.sha256()
        files = [weights, *directory.glob("*.json"), *directory.glob("*/config.json")]
        vocabulary = directory / "vocab.txt"
        if vocabulary.is_file():
            files.append(vocabulary)
        for path in sorted(files):
            with path.open("rb") as stream:
                digest.update(path.relative_to(directory).as_posix().encode("utf-8"))
                digest.update(hashlib.file_digest(stream, "sha256").digest())
        self.identity = f"{model_name}:{digest.hexdigest()}"
        self._prefix = (
            BGE_QUERY_PREFIX if model_name == "BAAI/bge-small-en-v1.5" else ""
        )
        self._model = SentenceTransformer(
            str(directory.resolve()),
            device=device,
            local_files_only=True,
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True},
        )
        self._tokenizer = self._model.tokenizer
        if not self._tokenizer.is_fast:
            raise ValueError("The embedding model requires a fast tokenizer")
        self.dimension = self._model.get_embedding_dimension()
        self.sequence_limit = self._model.max_seq_length
        self.special_tokens = self._tokenizer.num_special_tokens_to_add(pair=False)

    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Map ordinary content tokens to original character positions."""
        encoded = self._tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )
        return encoded["offset_mapping"]

    def token_count(self, text: str) -> int:
        """Count content tokens without an implicit truncation step."""
        return len(
            self._tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
        )

    def passages(self, texts: list[str]) -> list[list[float]]:
        """Encode normalized passage vectors for cosine search."""
        if any(
            self.token_count(text) + self.special_tokens > self.sequence_limit
            for text in texts
        ):
            raise ValueError("Embedding input exceeds the encoder token limit")
        return self._model.encode(
            texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False
        ).tolist()

    def query(self, text: str) -> list[float]:
        """Apply BGE's retrieval prefix on the query side only."""
        return self.passages([self._prefix + text])[0]
