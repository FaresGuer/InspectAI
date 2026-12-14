# Evidence-selection LoRA pilot

The pilot adapts the existing Qwen2.5-1.5B-Instruct evidence selector. It keeps
the original model weights frozen and trains rank-8 LoRA matrices in the
attention projections on the JSON assistant completion. The input uses the
same numbered-evidence prompt as the RAG CLI. The target is either the number
of a directly supporting sentence or an empty selection. The application
still resolves each number to its original PDF excerpt.
[Qwen model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) ·
[Hugging Face PEFT LoRA reference](https://huggingface.co/docs/peft/main/en/package_reference/lora)

## Data and evaluation

The [annotation manifest](../rag/evaluation/adapter_labels.json) pins the
publisher PDFs and separates them by document. The UNO R4 Minima, Mega 2560,
Nano Every and Adafruit ADC manuals provide 36 distinct training questions.
Shuffling and varying the distractors produces 96 training examples, evenly
split between supported questions and abstentions. The separate Arduino Nano
ESP32 manual provides nine validation examples. Preparation checks publisher
PDF hashes, exact sentence anchors and the split boundaries. The downloaded
manuals and generated examples are local artifacts.

The Pico-series manual is reserved for a comparison against the original
Ollama model. The comparison replays the exact passages from
`artifacts/m4/pico-retrieval-ablation/rerank20/predictions.json`, uses the
same citation handling, and checks that the two models have the same
quantization. It reports correct cited answers, abstentions and invalid
selections separately. The Pico questions have already been used to study
retrieval. This is a held-out manual for adapter training and an existing
development benchmark for the product.

## Reproduce

Use the existing Python 3.11 RAG environment with the optional adapter extra.
Place the publisher PDFs in `artifacts/m4/adapter/manuals/` using the filenames
in the annotation manifest. Obtain the matching Qwen tokenizer, configuration
and safetensors using the pinned revision below. The weight file is about
3.1 GB and its SHA-256 is verified before model loading.

```powershell
.\.venv\Scripts\python.exe -m pip install -c requirements-dev.lock -c requirements-ml.lock -c requirements-tracking.lock -c requirements-rag.lock -c requirements-adapter.lock -e '.[rag,adapter]'
.\.venv\Scripts\hf.exe download Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --local-dir artifacts/m4/adapter/base
$env:HF_HUB_OFFLINE = '1'
$env:USE_HUB_KERNELS = '0'
.\.venv\Scripts\python.exe -m inspectai_rag.adapter_data --labels rag/evaluation/adapter_labels.json --manuals artifacts/m4/adapter/manuals --output artifacts/m4/adapter/data-v1.json
.\.venv\Scripts\python.exe -m inspectai_rag.adapter_training train --base artifacts/m4/adapter/base --dataset artifacts/m4/adapter/data-v1.json --output artifacts/m4/adapter/run-v2 --device cuda --epochs 3 --max-tokens 768
.\.venv\Scripts\python.exe -m inspectai_rag.adapter_training export --base artifacts/m4/adapter/base --run artifacts/m4/adapter/run-v2 --output artifacts/m4/adapter/merged-v2
```

Use fresh output paths to reproduce a completed run. The CUDA profile uses
bfloat16, native PyTorch attention and activation checkpointing. The CLI also
exposes a CPU training path.

### Import the matched Ollama candidate

Use the [llama.cpp b13267 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13267).
Extract the source under `artifacts/m4/adapter/llama-b13267/src` and the
`llama-b13267-bin-win-cpu-x64.zip` archive under
`artifacts/m4/adapter/llama-b13267/bin`. The Windows archive's published
SHA-256 is `d1ece60cfb215e689e3e75bbfafd9e12f32a063d293e1a8b319710325bc30d01`.
Exporting through GGUF lets the candidate use the original model's Q4_K_M
quantization. The comparison enforces that format and the original chat
template. [Ollama model import](https://docs.ollama.com/import)

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps 'sentencepiece==0.2.3'
$tool = 'artifacts/m4/adapter/llama-b13267'
$merged = 'artifacts/m4/adapter/merged-v2'
.\.venv\Scripts\python.exe "$tool/src/llama.cpp-b13267/convert_hf_to_gguf.py" $merged --outtype f16 --outfile "$merged/inspectai-evidence-f16.gguf"
& "$tool/bin/llama-quantize.exe" "$merged/inspectai-evidence-f16.gguf" "$merged/inspectai-evidence-q4_k_m.gguf" Q4_K_M 6
$base = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/show' -Method Post -ContentType 'application/json' -Body '{"model":"qwen2.5:1.5b"}'
$quote = '"""'
$content = @('FROM ./inspectai-evidence-q4_k_m.gguf', "TEMPLATE $quote$($base.template)$quote", '') -join [Environment]::NewLine
$modelfile = Join-Path (Resolve-Path $merged).Path 'Modelfile.gguf'
[IO.File]::WriteAllText($modelfile, $content, [Text.UTF8Encoding]::new($false))
ollama create inspectai-evidence:v1 -f $modelfile
.\.venv\Scripts\python.exe -m inspectai_rag.adapter_evaluation --labels rag/evaluation/pico_manual.json --dataset artifacts/m4/adapter/data-v1.json --run artifacts/m4/adapter/run-v2 --baseline artifacts/m4/pico-retrieval-ablation/rerank20 --model inspectai-evidence:v1 --output artifacts/m4/adapter/pico-comparison-v1
```

Ollama evaluation uses the baseline run's CPU settings.

## Training measurements

The three-epoch run completed in 158.6 seconds on the RTX 3050. It trained
2,179,072 of 1,545,893,376 parameters and peaked at 3,181 MiB of CUDA tensor
allocation. The lowest validation completion loss was 0.00038 in epoch 3,
compared with 0.26867 before training. Those losses describe nine questions
on the validation manual. See `artifacts/m4/adapter/run-v2/training.json`.

## Served comparison on the Pico manual

The two Ollama models used the same frozen reranked passages, CPU settings,
chat template and Q4_K_M quantization. The trained candidate is available under
the separate local tag `inspectai-evidence:v1`.

| Measure | Original Qwen2.5 1.5B | LoRA candidate |
| --- | ---: | ---: |
| Correct answers with the designated citation | 1/8 | 4/8 |
| Correct abstentions on unsupported questions | 0/4 | 0/4 |
| Invalid selections | 0 | 0 |

The candidate correctly cited the BOOTSEL procedure, serial interfaces, SWD
probe protocol and binary metadata utility. Both models answered all four
unsupported questions with unrelated excerpts. The pilot trained on five or
six candidates at a time, while the frozen Pico questions presented 39 to 73
sentences. Each supported Pico question had at least one candidate with its
expected terms on the designated page. These results support a limited gain
in evidence selection on this manual. Abstention on wider lists still needs
validation and improvement.

On the separate Nano ESP32 validation manual's compact prompts, the original
Ollama model selected 3/6 supported excerpts and abstained on 0/3 unsupported
questions. The adapter selected 6/6 and abstained on 2/3. These validation
questions were used for checkpoint selection. The diagnostic is logged in
`compact-validation.json` alongside the Pico results.

Metrics and both models' answers are saved in
`artifacts/m4/adapter/pico-comparison-v1/`. The candidate is intended for
opt-in experiments.
