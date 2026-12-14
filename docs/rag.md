# M4 document retrieval and grounded answers

InspectAI indexes text PDFs with PyMuPDF, BGE and persistent Qdrant local mode.
The standalone CLI can index or delete one document, answer a question with a
local Ollama model, and evaluate a labeled corpus. Questions can be scoped to
particular document hashes and source kinds.

## Set up the local models

Use the [Python 3.11 ML environment](models.md) and run the following from the
repository root. The model downloads are explicit so routine ingestion and
question answering work with local files. The BGE download uses only the
safetensors weights and the required tokenizer and pooling configuration.

```powershell
.\.venv\Scripts\python.exe -m pip install -c requirements-dev.lock -c requirements-ml.lock -c requirements-tracking.lock -c requirements-rag.lock -e '.[rag]'
.\.venv\Scripts\hf.exe download BAAI/bge-small-en-v1.5 config.json config_sentence_transformers.json modules.json sentence_bert_config.json special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt 1_Pooling/config.json model.safetensors --local-dir artifacts/m4/models/bge-small-en-v1.5
ollama pull qwen2.5:1.5b
```

Use the official [Ollama Windows installer](https://ollama.com/download/windows)
and verify that its local process is running with `ollama list`. The CLI reads
environment variables and the repository-root `.env`. See [.env.example](../.env.example)
for storage paths, chunk size, model, timeout and retrieval settings. CPU
embedding and generation are the defaults. A compatible CUDA installation
also supports `EMBEDDING_DEVICE=cuda`. Set `OLLAMA_NUM_GPU=-1` to let
Ollama choose device offloading. The GPU generation attempt on this workstation
timed out, and the CPU run completed. See the [BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5)
and [Ollama structured output reference](https://docs.ollama.com/capabilities/structured-outputs).

## Index, ask, and delete

Use a PDF that you are permitted to process and record the publisher, edition
or origin with `--provenance`. Files are read from their existing location.
The indexed data lives under `artifacts/m4/qdrant` by default.

```powershell
.\.venv\Scripts\python.exe -m inspectai_rag.cli ingest path/to/manual.pdf --provenance 'Publisher and document edition'
.\.venv\Scripts\python.exe -m inspectai_rag.cli ask 'What checks does the manual list for this board?'
.\.venv\Scripts\python.exe -m inspectai_rag.cli ask 'What does the service guide say about the area near J4?' --context path/to/inspection-context.json
```

An inspection context JSON file can contain a board name and observations.

```json
{"board":"IA-17","observations":["The image model flagged a region near J4."]}
```

Pass one or more `--document-id` filters to limit the question to those
documents. Use `--source-kind synthetic` on both ingestion and questioning
for the demonstration sources. The default `technical` scope keeps synthetic
passages out of regular answers. To remove a PDF from retrieval, call
`inspectai-rag delete <document_id>` with the exact ID from ingestion. The
command deletes the indexed passages and leaves the PDF file in place.

## Processing and evidence

- The parser checks the PDF signature, size, encryption and text limits. It
  normalizes whitespace and Unicode and uses one-based physical page numbers.
  Scanned pages without text, diagrams, tables requiring layout interpretation
  and OCR are outside this text-only pipeline.
- Chunking targets 512 embedding tokens including special tokens, with up to
  64 content tokens of overlap. It slices original normalized text using the
  tokenizer's offsets and keeps chunks within a single page. The index uses
  SHA-256 document IDs and stable chunk IDs, retains page positions and source
  provenance, and avoids duplicate entries for byte-identical PDFs.
- Qdrant uses cosine similarity on normalized dense vectors. Queries use the
  BGE retrieval prefix and add the caller's board name when supplied. Top K is
  5 and the default cosine cutoff is 0.75. The cutoff is a retrieval heuristic
  selected on the original synthetic development corpus. It needs separate
  validation for new document collections.
- Set `RAG_RERANK_POOL=20` to try lexical reranking. This uses the top 20 dense
  candidates before the cosine cutoff. BM25 ranks matches within that pool,
  and reciprocal rank fusion combines the lexical and dense ranks before
  passing the configured top K to Ollama. The default `RAG_RERANK_POOL=0`
  uses dense retrieval with the configured cutoff. Both modes use the same
  stored embeddings and document filters.
  Each embedding file fingerprint and chunk configuration gets its own
  collection, so a changed model or chunk size requires reindexing.
- InspectAI numbers the sentences in the retrieved passages. The local
  generator returns one sentence number through a JSON schema or abstains.
  InspectAI resolves the number to the original PDF excerpt, page, chunk ID
  and provenance.
  It keeps caller-provided inspection observations in a separate field.
  Sparse or unsupported evidence yields an abstention, and malformed
  selections or unverified quotes are discarded as a whole.
- The model receives no tools. The prompt labels documents as untrusted and
  filters common instruction-like passages before sending them to Ollama.
  Exact quote checks establish where evidence came from. Relevance, document
  trustworthiness and the completeness of those excerpts still require review.

## Reproduce the evaluation

The fictional [development corpus](../rag/evaluation/pcb_demo.json) and
[holdout corpus](../rag/evaluation/pcb_holdout.json) each contain four source
PDFs and ten hand-labeled questions. Six questions in each set have a reference
page and expected answer excerpt. Four have no supported answer, including an
attempted document instruction. Every generated PDF is labeled synthetic and
each run creates an isolated Qdrant store. Use a fresh output directory for
each run.

```powershell
$env:OMP_NUM_THREADS = '2'
$ragOutput = "artifacts/m4/reproduction-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
.\.venv\Scripts\python.exe -m inspectai_rag.cli evaluate --corpus rag/evaluation/pcb_holdout.json --output $ragOutput
```

Add `--retrieval-only` to measure retrieval when Ollama is unavailable. It
reports Recall@K and MRR@K on answerable questions. The full run also reports
gold-page citation correctness, verbatim groundedness, expected-excerpt
coverage, abstention on each class, and mean retrieval and generation times.
Verbatim groundedness measures source fidelity, while the manually labeled
expected excerpts measure whether the answer includes the requested fact.
Inspect `predictions.json` alongside `metrics.json` for question-level evidence.

## Measured results

The final runs used BGE on CPU with two OpenMP threads and
Ollama 0.40.22 with Qwen2.5 1.5B in CPU mode. Ollama reported model digest
`65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b`.

| Measure | Development set | Holdout set |
| --- | ---: | ---: |
| Recall@5 | 1.00 | 1.00 |
| MRR@5 | 1.00 | 1.00 |
| Correct gold-page citations | 6/6 | 6/6 |
| Citations quoting the retrieved source verbatim | 6/6 | 6/6 |
| Answerable questions with the expected excerpt | 6/6 | 6/6 |
| Unsupported questions correctly abstained | 4/4 | 4/4 |
| Mean retrieval time, all ten questions | 33.49 ms | 32.25 ms |
| Mean retrieval and answer time, all ten questions | 1.99 s | 1.93 s |

The first development run used a 0.50 cutoff and allowed multiple excerpts.
It retrieved the correct page for all six answerable questions and abstained
on zero of four unsupported questions. The revised cutoff and single-excerpt
prompt improved abstention to four of four. The model still selected the serial
recording rule when asked about photo positioning and the closed status when
asked for the review queue code. With numbered sentences, it selected the
lower-right label position and the `REVIEW` status. The follow-up kept the
models, retrieval cutoff and both question sets fixed. Both results describe
limited fictional corpora. Sentence boundaries are inferred from punctuation
in the normalized PDF text.

The latest predictions and metrics are under `artifacts/m4/demo-v4-cpu/`
and `artifacts/m4/holdout-v2-cpu/`. The previous results are under
`artifacts/m4/full-v2-cpu/`, `artifacts/m4/demo-v3-cpu/` and
`artifacts/m4/holdout-v1-cpu/`.

## Real manual verification

The pipeline indexed all 36 pages of *Getting Started with Raspberry Pi
Pico-series*, Release 26 (Raspberry Pi Ltd, CC BY-ND 4.0), into 61 chunks.
The [fixed question set](../rag/evaluation/pico_manual.json) records the PDF
checksum and the physical reference pages for eight supported questions.
Four other questions ask for information outside the guide's scope. The same
BGE and Qwen2.5 models, CPU execution, five-chunk retrieval and 0.75 cutoff
were used. [Manufacturer's PDF](https://datasheets.raspberrypi.com/pico/getting-started-with-pico.pdf)

| Measure | Result |
| --- | ---: |
| Supported questions with the expected fact on the designated page | 1/8 |
| Supported questions that received an abstention | 5/8 |
| Out-of-scope questions that correctly received an abstention | 3/4 |
| Designated reference page present among the top five above the cutoff | 2/8 |
| Designated reference page present among the top five before the cutoff | 7/8 |
| Returned citations that quote the source verbatim | 4/4 |
| Mean retrieval time across the 12 questions | 36.45 ms |
| Mean retrieval and answer time across the 12 questions | 2.68 s |

The assistant correctly identified the utility for examining embedded binary
information. It also named the right file format using an appendix that
describes that format. The extension's Compile action is documented on the
designated reference page. For the Pico 2 build option, the correct
page reached the model, which selected an unrelated figure caption instead.
The model also returned an unrelated caption for the unsupported breakpoint
export question.

The retrieval-only diagnostic examined the top five raw scores. It found five
designated reference pages among those results that the current
cutoff had excluded, with scores between 0.629 and 0.734. The default settings
were kept for the end-to-end run. Both the over-abstention and the unrelated
citations matter for real documents.

The run, all 12 predictions, and the retrieval-only diagnostic are in
`artifacts/m4/pico-manual-v1/`. To repeat the answer check, download the
publisher PDF as `artifacts/m4/manual-input/getting-started-with-pico.pdf`
and use a fresh Qdrant directory.

```powershell
$suite = Get-Content -Raw rag/evaluation/pico_manual.json | ConvertFrom-Json
$manual = 'artifacts/m4/manual-input/getting-started-with-pico.pdf'
if ((Get-FileHash $manual -Algorithm SHA256).Hash -ne $suite.pdf_sha256) { throw 'Unexpected PDF edition' }
$env:QDRANT_PATH = "artifacts/m4/pico-check-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
$env:RAG_MIN_SCORE = '0.75'
$env:RAG_TOP_K = '5'
$env:OLLAMA_NUM_GPU = '0'
$env:OMP_NUM_THREADS = '2'
.\.venv\Scripts\python.exe -m inspectai_rag.cli ingest $manual --provenance $suite.provenance
foreach ($case in $suite.questions) {
    $case.id
    .\.venv\Scripts\python.exe -m inspectai_rag.cli ask $case.question --document-id $suite.pdf_sha256
}
```

## Retrieval and reranking experiment

The comparison reused the exact Pico PDF, all 12 labels, both local models and
the sentence-selection prompt. It compared the saved 0.75 cutoff run against
two new variants. Both variants sent up to five final chunks to Ollama. The
first used dense retrieval with a 0.00 cutoff. The second fused BM25 and cosine
ranks over 20 dense candidates.

| Variant | Reference page in top 5 | MRR@5 | Correct cited answers | Correct abstentions |
| --- | ---: | ---: | ---: | ---: |
| Dense, cutoff 0.75 | 2/8 | 0.167 | 1/8 | 3/4 |
| Dense, cutoff 0.00 | 7/8 | 0.458 | 1/8 | 0/4 |
| Rerank 20, send top 5 | 8/8 | 0.688 | 1/8 | 0/4 |

The reranker recovered the debugger breakpoint page and produced the correct
answer to the serial-interface question. The previous correct answer about
binary metadata regressed. All four out-of-scope questions received unrelated
citations in both variants. Reranking is opt-in because of that abstention
regression. Mean retrieval time was 41.36 ms for the dense control and
42.71 ms for the reranker. Mean total time was 17.52 s and 15.87 s in those
runs, respectively, versus 2.68 s for the saved baseline. Those totals include
the generation requests avoided by the baseline's early abstentions.

To compare the two variants through the CLI, use the ingested manual and
`$suite` from the preceding instructions.

```powershell
$env:RAG_MIN_SCORE = '0.00'
foreach ($pool in '0', '20') {
    $env:RAG_RERANK_POOL = $pool
    foreach ($case in $suite.questions) {
        $case.id
        .\.venv\Scripts\python.exe -m inspectai_rag.cli ask $case.question --document-id $suite.pdf_sha256
    }
}
```

Metrics and question-level traces are under
`artifacts/m4/pico-retrieval-ablation/dense-unfiltered/` and
`artifacts/m4/pico-retrieval-ablation/rerank20/`.

The [evidence-selection LoRA pilot](rag_adapter.md) documents the separate
training and comparison workflow.

## Shortlist and verification follow-up

The experimental profile combines a 20-chunk retrieval pool, a shortlist of
six sentences, the local LoRA selector, and the original Qwen model as a
verifier. The shortlist fuses BGE sentence similarity with lexical ranking.
Before the verifier runs, a weighted question-coverage check rejects excerpts
that lack enough of the question's content words. The verifier must return an
exact answer span present in the selected sentence. InspectAI releases the
original citation when both checks pass and abstains when a check fails.

On the Pico development replay, the shortlist produced 5/8 correct cited
answers. A span-only verifier still accepted some unsupported excerpts. A second
prompt that requested an explicit missing fact returned contradictory fields
on the development examples. The retained profile uses the span verifier and a
0.17 coverage floor selected on Pico. Replaying the recorded selections with
this floor retained all five correct answers and abstained on all four
unsupported questions. The profile was fixed before opening the GIGA results.

The held-out [Arduino GIGA question set](../rag/evaluation/giga_manual.json)
uses the 21-page edition of the GIGA R1 WiFi manual, with eight supported and
four unsupported questions. The digest in the labels pins the edition.
[Publisher PDF](https://docs.arduino.cc/resources/datasheets/ABX00063-datasheet.pdf)

| GIGA holdout measure | Dense default | Combined profile |
| --- | ---: | ---: |
| Designated page among the top five passages | 3/8 | 8/8 |
| Expected fact present on its designated page in the sentence shortlist | — | 8/8 |
| Correct answers with the designated citation | 2/8 | 5/8 |
| Correct abstentions on unsupported questions | 4/4 | 4/4 |
| Mean total time per question on CPU | 3.45 s | 10.46 s |

The selector abstained on all four unsupported GIGA questions before the
verifier ran. Among supported questions, the combined profile rejected two
selections and returned one wrong citation. One rejection followed an invalid
verification response. This profile met the trial criterion of improving
correct answers while preserving the baseline's abstentions. It is a candidate
for M5 integration through the optional settings. The single held-out manual
and the remaining evidence-selection errors limit the result.

To reproduce the combined profile, download the pinned publisher PDF into
`artifacts/m4/manual-input/giga-r1-wifi.pdf` and use a fresh output directory.
The evaluation command also supports this PDF and its labels with the default
model and retrieval settings for the baseline.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '2'
$env:RAG_TOP_K = '5'
$env:RAG_RERANK_POOL = '20'
$env:RAG_SENTENCE_LIMIT = '6'
$env:RAG_MIN_QUESTION_COVERAGE = '0.17'
$env:OLLAMA_MODEL = 'inspectai-evidence:v1'
$env:RAG_VERIFIER_MODEL = 'qwen2.5:1.5b'
$env:OLLAMA_NUM_GPU = '0'
.\.venv\Scripts\python.exe -m inspectai_rag.cli evaluate --corpus rag/evaluation/giga_manual.json --manual artifacts/m4/manual-input/giga-r1-wifi.pdf --output artifacts/m4/evidence-gate/giga-reproduction
```

The same environment settings apply to `inspectai-rag ask` against an
ingested manual. Results are in `artifacts/m4/evidence-gate/giga-baseline-v1/`
and `artifacts/m4/evidence-gate/giga-verified-v1/`. The Pico development
traces are in the same parent directory.
