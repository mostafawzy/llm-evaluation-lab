"""Config-driven PEFT / LoRA fine-tuning pipeline with leakage checks and Ollama export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .runner import build_messages
from .schema import Dataset, sha256_bytes


class LoraParams(BaseModel):
    r: int = Field(default=16, ge=1, le=256)
    alpha: int = Field(default=32, ge=1, le=512)
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )


class TrainParams(BaseModel):
    epochs: int = Field(default=3, ge=1, le=50)
    batch_size: int = Field(default=4, ge=1, le=128)
    gradient_accumulation_steps: int = Field(default=2, ge=1, le=64)
    learning_rate: float = Field(default=2e-4, gt=0)
    max_seq_length: int = Field(default=1024, ge=128, le=16384)
    seed: int = 42
    use_4bit: bool = False


class FineTuneConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    description: str = ""
    base_model: str = "Qwen/Qwen3-1.7B"
    ollama_base_model: str = "qwen3:1.7b"
    ollama_model_name: str = "qwen3-support-lora"
    train_dataset: Path
    exclude_leakage_from: list[Path] = Field(default_factory=list)
    corpus: Path | None = None
    include_corpus_in_prompt: bool = False
    system_prompt: str
    output_dir: Path = Path("runs/peft")
    lora: LoraParams = Field(default_factory=LoraParams)
    training: TrainParams = Field(default_factory=TrainParams)

    def resolve_paths(self, base: Path) -> FineTuneConfig:
        updates: dict[str, Any] = {}
        if not self.train_dataset.is_absolute():
            updates["train_dataset"] = (base / self.train_dataset).resolve()
        if self.corpus is not None and not self.corpus.is_absolute():
            updates["corpus"] = (base / self.corpus).resolve()
        if not self.output_dir.is_absolute():
            updates["output_dir"] = (base / self.output_dir).resolve()
        updates["exclude_leakage_from"] = [
            p if p.is_absolute() else (base / p).resolve() for p in self.exclude_leakage_from
        ]
        return self.model_copy(update=updates)


class FineTuneManifest(BaseModel):
    name: str
    base_model: str
    ollama_model_name: str
    train_dataset: str
    train_dataset_sha256: str
    record_count: int
    sft_file: str
    modelfile: str
    adapter_dir: str | None = None
    dry_run: bool
    lora: LoraParams
    training: TrainParams


def load_finetune_config(path: Path) -> FineTuneConfig:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping")
    return FineTuneConfig.model_validate(data).resolve_paths(path.resolve().parent)


def _normalise_question(text: str) -> str:
    return " ".join(text.casefold().split())


def check_split_leakage(train: Dataset, eval_paths: list[Path]) -> None:
    """Raise ValueError if any training question appears verbatim in dev/test splits."""
    train_questions = {_normalise_question(c.question): c.id for c in train.cases}
    for path in eval_paths:
        other = Dataset.load(path)
        for case in other.cases:
            norm = _normalise_question(case.question)
            if norm in train_questions:
                raise ValueError(
                    f"Data leakage detected: train case {train_questions[norm]!r} matches "
                    f"{path.name} case {case.id!r}"
                )


def prepare_sft_records(config: FineTuneConfig) -> tuple[Dataset, list[dict[str, Any]]]:
    dataset = Dataset.load(config.train_dataset)
    if config.exclude_leakage_from:
        check_split_leakage(dataset, config.exclude_leakage_from)

    corpus_text: str | None = None
    if config.corpus is not None:
        corpus_text = config.corpus.read_text(encoding="utf-8")

    records: list[dict[str, Any]] = []
    for case in dataset.cases:
        context = corpus_text if config.include_corpus_in_prompt else None
        messages = [
            *build_messages(config.system_prompt, case, context),
            {"role": "assistant", "content": case.reference_answer},
        ]
        records.append({"id": case.id, "messages": messages})
    return dataset, records


def write_ollama_modelfile(config: FineTuneConfig, output_dir: Path) -> Path:
    modelfile = output_dir / "Modelfile"
    escaped = config.system_prompt.replace('"', '\\"')
    content = (
        f"FROM {config.ollama_base_model}\n"
        f"ADAPTER ./adapter\n"
        f'SYSTEM "{escaped}"\n'
        f"PARAMETER temperature 0\n"
        f"PARAMETER seed {config.training.seed}\n"
    )
    modelfile.write_text(content, encoding="utf-8")
    return modelfile


def run_lora_training(config: FineTuneConfig, dry_run: bool = False) -> FineTuneManifest:
    """Prepare SFT chat records, verify zero split leakage, and optionally run LoRA SFT."""
    dataset, records = prepare_sft_records(config)
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    sft_path = output_dir / "train_sft.jsonl"
    sft_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n").encode()
    sft_path.write_bytes(sft_bytes)
    modelfile = write_ollama_modelfile(config, output_dir)

    adapter_dir: Path | None = None
    if not dry_run:
        adapter_dir = _train_with_peft(config, records, output_dir / "adapter")

    manifest = FineTuneManifest(
        name=config.name,
        base_model=config.base_model,
        ollama_model_name=config.ollama_model_name,
        train_dataset=dataset.name,
        train_dataset_sha256=sha256_bytes(config.train_dataset.read_bytes()),
        record_count=len(records),
        sft_file=str(sft_path),
        modelfile=str(modelfile),
        adapter_dir=str(adapter_dir) if adapter_dir else None,
        dry_run=dry_run,
        lora=config.lora,
        training=config.training,
    )
    (output_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2) + "\n")
    return manifest


def _train_with_peft(
    config: FineTuneConfig, records: list[dict[str, Any]], adapter_dir: Path
) -> Path:  # pragma: no cover - requires optional GPU/ML extra `uv sync --extra peft`
    try:
        import torch
        from datasets import Dataset as HFDataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as error:
        raise RuntimeError(
            "PEFT dependencies are not installed. Run: uv sync --extra peft"
        ) from error

    quant_config = (
        BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        if config.training.use_4bit
        else None
    )
    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config.base_model,
        quantization_config=quant_config,
        device_map="auto",
    )
    lora = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        target_modules=config.lora.target_modules,
        task_type="CAUSAL_LM",
    )
    hf_dataset = HFDataset.from_list([{"messages": r["messages"]} for r in records])
    sft_args = SFTConfig(
        output_dir=str(adapter_dir),
        num_train_epochs=config.training.epochs,
        per_device_train_batch_size=config.training.batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        max_length=config.training.max_seq_length,
        seed=config.training.seed,
        logging_steps=5,
        save_strategy="no",
        report_to=[],
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=hf_dataset,
        processing_class=tokenizer,
        peft_config=lora,
    )
    trainer.train()
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    return adapter_dir
