"""Standalone CLI for the M4 document and copilot workflows."""

import argparse
import json
import sys
from pathlib import Path

from inspectai_rag.config import RagSettings


def main(argv: list[str] | None = None) -> int:
    """Run one RAG operation and return a shell exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="Index a local text PDF")
    ingest.add_argument("pdf", type=Path)
    ingest.add_argument("--provenance", required=True)
    ingest.add_argument(
        "--source-kind", choices=["technical", "synthetic"], default="technical"
    )
    delete = commands.add_parser(
        "delete", help="Remove one document's indexed passages"
    )
    delete.add_argument("document_id")
    chat = commands.add_parser(
        "ask", help="Answer a question from matching PDF excerpts"
    )
    chat.add_argument("question")
    chat.add_argument("--context", type=Path, help="Path to a JSON inspection context")
    chat.add_argument("--document-id", action="append", default=[])
    chat.add_argument(
        "--source-kind", choices=["technical", "synthetic"], default="technical"
    )
    evaluate = commands.add_parser("evaluate", help="Evaluate against a labeled corpus")
    evaluate.add_argument("--corpus", type=Path, required=True)
    evaluate.add_argument(
        "--manual", type=Path, help="Evaluate a checksum-pinned real PDF"
    )
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args(argv)

    try:
        from inspectai_rag.answer import InspectionContext, OllamaProvider, ask
        from inspectai_rag.embeddings import SentenceEmbedder
        from inspectai_rag.index import DocumentIndex

        settings = RagSettings()
        embedder = SentenceEmbedder(
            settings.embedding_model_dir,
            settings.embedding_device,
            settings.embedding_model,
        )
        provider = OllamaProvider(
            settings.ollama_base_url,
            settings.ollama_model,
            settings.ollama_timeout_seconds,
            num_gpu=settings.ollama_num_gpu,
        )
        verifier = (
            OllamaProvider(
                settings.ollama_base_url,
                settings.rag_verifier_model,
                settings.ollama_timeout_seconds,
                num_gpu=settings.ollama_num_gpu,
            )
            if settings.rag_verifier_model
            else None
        )
        if args.command == "evaluate":
            from inspectai_rag.evaluation import evaluate as evaluate_corpus

            result = evaluate_corpus(
                args.corpus,
                args.output,
                embedder,
                settings,
                None if args.retrieval_only else provider,
                manual_path=args.manual,
                verifier=verifier,
            )
        else:
            index = DocumentIndex(
                settings.qdrant_path,
                settings.qdrant_collection,
                embedder,
                chunk_size=settings.rag_chunk_size,
                overlap=settings.rag_chunk_overlap,
                max_bytes=settings.max_upload_size_mb * 1024**2,
                rerank_pool=settings.rag_rerank_pool,
            )
            try:
                if args.command == "ingest":
                    result = index.ingest(args.pdf, args.provenance, args.source_kind)
                elif args.command == "delete":
                    result = {
                        "document_id": args.document_id,
                        "removed_chunks": index.delete(args.document_id),
                    }
                else:
                    context = None
                    if args.context:
                        with args.context.open("rb") as stream:
                            data = stream.read(12_001)
                        if len(data) > 12_000:
                            raise ValueError(
                                "Inspection context exceeds the size limit"
                            )
                        context = InspectionContext.model_validate_json(
                            data.decode("utf-8-sig")
                        )
                    run = ask(
                        index,
                        provider,
                        args.question,
                        limit=settings.rag_top_k,
                        min_score=settings.rag_min_score,
                        context=context,
                        document_ids=tuple(args.document_id),
                        source_kind=args.source_kind,
                        sentence_limit=settings.rag_sentence_limit,
                        verifier=verifier,
                        min_question_coverage=settings.rag_min_question_coverage,
                    )
                    result = run.answer.model_dump()
            finally:
                index.close()
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"RAG error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
