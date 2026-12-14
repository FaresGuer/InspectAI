"""Train a local LoRA adapter for InspectAI's evidence-selection response."""

import argparse
import hashlib
import json
import math
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from inspectai_rag.adapter_data import SelectionExample
from inspectai_rag.answer import InspectionContext, selection_messages

QWEN_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
QWEN_WEIGHTS_SHA256 = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]


@dataclass(frozen=True)
class EncodedExample:
    """A tokenized chat and the boundary before the supervised completion."""

    tokens: list[int]
    prompt_length: int


def file_hash(path: Path) -> str:
    """Hash artifacts without reading an entire checkpoint into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_splits(path: Path) -> tuple[list[SelectionExample], list[SelectionExample]]:
    """Validate the prepared examples and their split boundaries."""
    data = json.loads(path.read_text(encoding="utf-8"))
    train = [SelectionExample.model_validate(row) for row in data["train"]]
    validation = [SelectionExample.model_validate(row) for row in data["validation"]]
    train_docs = {row.document_id for row in train}
    validation_docs = {row.document_id for row in validation}
    holdout_docs = set(data["held_out_pdf_sha256"])
    if not train or not validation or not holdout_docs:
        raise ValueError("Training, validation, and holdout identities are required")
    if train_docs & validation_docs or (train_docs | validation_docs) & holdout_docs:
        raise ValueError("A PDF appeared in multiple data splits")
    for split in (train, validation):
        if {row.selection is None for row in split} != {True, False}:
            raise ValueError("Each split needs supported and unsupported examples")
    return train, validation


def encode_example(tokenizer, row: SelectionExample, max_tokens: int) -> EncodedExample:
    """Tokenize the production prompt and the known JSON answer without truncation."""
    messages = selection_messages(row.question, InspectionContext(), row.excerpts)
    target = json.dumps(
        {"selections": [] if row.selection is None else [row.selection]},
        separators=(",", ":"),
    )
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True
    )["input_ids"]
    tokens = tokenizer.apply_chat_template(
        [*messages, {"role": "assistant", "content": target}],
        tokenize=True,
        return_dict=True,
    )["input_ids"]
    if tokens[: len(prompt)] != prompt or len(tokens) <= len(prompt):
        raise ValueError(
            f"Qwen chat template did not preserve the prompt for {row.question_id}"
        )
    if len(tokens) > max_tokens:
        raise ValueError(
            f"Example {row.question_id} has {len(tokens)} tokens, "
            f"above the {max_tokens}-token limit"
        )
    return EncodedExample(tokens, len(prompt))


def completion_loss(model, row: EncodedExample, device: torch.device) -> torch.Tensor:
    """Compute causal language-model loss exclusively on the assistant completion."""
    tokens = torch.tensor([row.tokens], device=device)
    target = tokens[:, row.prompt_length :]
    logits = model(
        input_ids=tokens, use_cache=False, logits_to_keep=target.shape[1] + 1
    ).logits
    return F.cross_entropy(logits[0, :-1].float(), target[0])


@torch.inference_mode()
def validation_loss(model, rows: list[EncodedExample], device: torch.device) -> float:
    """Measure completion loss on the separate validation manual."""
    model.eval()
    return mean(float(completion_loss(model, row, device)) for row in rows)


def _load_base(directory: Path, dtype: torch.dtype):
    weights = directory / "model.safetensors"
    if not weights.is_file() or not (directory / "tokenizer.json").is_file():
        raise ValueError("The local Qwen checkpoint and tokenizer files are required")
    if file_hash(weights) != QWEN_WEIGHTS_SHA256:
        raise ValueError(
            "Qwen checkpoint checksum differs from the pinned publisher release"
        )
    tokenizer = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        directory,
        dtype=dtype,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        use_kernels=False,
        attn_implementation="sdpa",
    )
    if model.config.model_type != "qwen2":
        raise ValueError("Expected the Qwen2 architecture from Qwen2.5-1.5B-Instruct")
    return model, tokenizer


def attach_adapter(model):
    """Add trainable LoRA layers and freeze the pretrained model."""
    wrapped = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            target_modules=TARGET_MODULES,
        ),
    )
    trainable = [
        name for name, param in wrapped.named_parameters() if param.requires_grad
    ]
    if not trainable or any(".lora_" not in name for name in trainable):
        raise RuntimeError("Expected only LoRA parameters to be trainable")
    return wrapped


def train(
    base: Path,
    dataset: Path,
    output: Path,
    *,
    epochs: int,
    max_tokens: int,
    device_name: str,
) -> dict:
    """Fit an adapter and publish the epoch with the lowest validation loss."""
    if output.exists() or not 1 <= epochs <= 20 or not 128 <= max_tokens <= 1024:
        raise ValueError("Choose a new output, 1–20 epochs and a 128–1024 token budget")
    training_rows, validation_rows = load_splits(dataset)
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available in the installed PyTorch environment")
    dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    if device.type == "cuda" and dtype != torch.bfloat16:
        raise ValueError("This CUDA configuration requires bfloat16 support; use CPU")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    rng = random.Random(42)
    base_model, tokenizer = _load_base(base, dtype)
    training_batch = [
        encode_example(tokenizer, row, max_tokens) for row in training_rows
    ]
    validation_batch = [
        encode_example(tokenizer, row, max_tokens) for row in validation_rows
    ]
    model = attach_adapter(base_model.to(device))
    if device.type == "cuda":
        model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
        torch.cuda.reset_peak_memory_stats(device)
    parameters = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=2e-4)
    output.mkdir(parents=True, exist_ok=False)
    initial = validation_loss(model, validation_batch, device)
    print(f"Frozen-base validation loss {initial:.5f}", flush=True)
    best = math.inf
    best_epoch = 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(training_batch)
        losses = []
        for start in range(0, len(training_batch), 4):
            batch = training_batch[start : start + 4]
            optimizer.zero_grad(set_to_none=True)
            for row in batch:
                loss = completion_loss(model, row, device)
                value = float(loss.detach())
                if not math.isfinite(value):
                    raise RuntimeError("Nonfinite adapter training loss")
                (loss / len(batch)).backward()
                losses.append(value)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
        score = validation_loss(model, validation_batch, device)
        if not math.isfinite(score):
            raise RuntimeError("Nonfinite adapter validation loss")
        result = {"epoch": epoch, "train_loss": mean(losses), "validation_loss": score}
        history.append(result)
        print(json.dumps(result), flush=True)
        if score < best:
            best, best_epoch = score, epoch
            model.save_pretrained(output / "adapter")

    report = {
        "base_revision": QWEN_REVISION,
        "base_weights_sha256": QWEN_WEIGHTS_SHA256,
        "dataset_sha256": file_hash(dataset),
        "train_examples": len(training_batch),
        "validation_examples": len(validation_batch),
        "max_tokens": max_tokens,
        "largest_example_tokens": max(
            len(row.tokens) for row in training_batch + validation_batch
        ),
        "device": str(device),
        "dtype": str(dtype),
        "total_parameters": sum(param.numel() for param in model.parameters()),
        "trainable_parameters": sum(param.numel() for param in parameters),
        "initial_validation_loss": initial,
        "best_validation_loss": best,
        "best_epoch": best_epoch,
        "epochs": history,
        "fit_seconds": time.perf_counter() - started,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
    }
    (output / "training.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def export(base: Path, run: Path, output: Path) -> None:
    """Merge the selected adapter into local safetensors for Ollama import."""
    if output.exists() or not (run / "training.json").is_file():
        raise ValueError("A finished run and a new export directory are required")
    torch.set_num_threads(4)
    model, tokenizer = _load_base(base, torch.bfloat16)
    wrapped = PeftModel.from_pretrained(model, run / "adapter", local_files_only=True)
    merged = wrapped.merge_and_unload(safe_merge=True).to(dtype=torch.float16)
    output.mkdir(parents=True, exist_ok=False)
    merged.save_pretrained(output)
    tokenizer.save_pretrained(output)
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "merges.txt",
        "vocab.json",
        "LICENSE",
    ):
        if (base / name).is_file():
            shutil.copyfile(base / name, output / name)
    (output / "Modelfile").write_text("FROM .\n", encoding="utf-8")


def main() -> None:
    """Train or export an adapter without accessing the network."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--base", type=Path, required=True)
    fit.add_argument("--dataset", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--epochs", type=int, default=3)
    fit.add_argument("--max-tokens", type=int, default=768)
    fit.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    pack = commands.add_parser("export")
    pack.add_argument("--base", type=Path, required=True)
    pack.add_argument("--run", type=Path, required=True)
    pack.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        report = train(
            args.base,
            args.dataset,
            args.output,
            epochs=args.epochs,
            max_tokens=args.max_tokens,
            device_name=args.device,
        )
        print(json.dumps(report, indent=2))
    else:
        export(args.base, args.run, args.output)


if __name__ == "__main__":
    main()
