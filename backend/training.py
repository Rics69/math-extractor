import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

DEFAULT_MODEL_NAME = "roberta-base"
DEFAULT_MAX_LENGTH = 256


class ParagraphDataset(Dataset):
    def __init__(self, encodings: Dict[str, List[int]], labels: List[int]):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def _ensure_columns(df: pd.DataFrame, filename: str) -> None:
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError(f"CSV '{filename}' must contain columns: text,label")


def load_data(train_csv: Path, val_csv: Path | None) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int], Dict[int, str]]:
    train_df = pd.read_csv(train_csv)
    _ensure_columns(train_df, str(train_csv))

    if val_csv and val_csv.exists():
        val_df = pd.read_csv(val_csv)
        _ensure_columns(val_df, str(val_csv))
        all_labels = sorted(set(train_df["label"].unique()) | set(val_df["label"].unique()))
    else:
        all_labels = sorted(train_df["label"].unique())
        n_samples = len(train_df)
        n_classes = len(all_labels)
        if n_samples < 2 * n_classes:
            print(
                f"WARNING: too few samples ({n_samples}) for stable split; using same data for train/val."
            )
            val_df = train_df.copy()
        else:
            test_size = max(0.2, n_classes / n_samples)
            try:
                train_df, val_df = train_test_split(
                    train_df,
                    test_size=test_size,
                    random_state=42,
                    stratify=train_df["label"],
                )
            except ValueError as exc:
                print(f"Stratified split failed ({exc}), fallback to random split.")
                train_df, val_df = train_test_split(
                    train_df,
                    test_size=test_size,
                    random_state=42,
                    stratify=None,
                )

    label2id = {label: idx for idx, label in enumerate(sorted(all_labels))}
    id2label = {idx: label for label, idx in label2id.items()}
    train_df = train_df.copy()
    val_df = val_df.copy()
    train_df["label_id"] = train_df["label"].map(label2id)
    val_df["label_id"] = val_df["label"].map(label2id)

    train_df = train_df.dropna(subset=["text", "label_id"])
    val_df = val_df.dropna(subset=["text", "label_id"])
    train_df["label_id"] = train_df["label_id"].astype(int)
    val_df["label_id"] = val_df["label_id"].astype(int)

    return train_df, val_df, label2id, id2label


def _oversample_train(df: pd.DataFrame) -> pd.DataFrame:
    target = int(df["label"].value_counts().max())
    balanced_parts = []
    for label, group in df.groupby("label"):
        if len(group) < target:
            sampled = group.sample(n=target, replace=True, random_state=42)
        else:
            sampled = group
        balanced_parts.append(sampled)
    balanced = pd.concat(balanced_parts).sample(frac=1.0, random_state=42).reset_index(drop=True)
    return balanced


def encode_dataset(df: pd.DataFrame, tokenizer: AutoTokenizer, max_length: int) -> Tuple[Dict[str, List[int]], List[int]]:
    encodings = tokenizer(
        list(df["text"].astype(str)),
        truncation=True,
        padding=False,
        max_length=max_length,
    )
    labels = list(df["label_id"].astype(int))
    return encodings, labels


def train_model(
    train_csv: Path,
    out_dir: Path,
    model_name: str,
    val_csv: Path | None = None,
    epochs: int = 4,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    max_length: int = DEFAULT_MAX_LENGTH,
    balance_train: bool = True,
    use_cpu: bool = False,
) -> None:
    print(f"Loading train data from {train_csv}")
    if val_csv:
        print(f"Validation data: {val_csv}")

    train_df, val_df, label2id, id2label = load_data(train_csv, val_csv)

    if balance_train:
        train_df = _oversample_train(train_df)

    print(f"Model backbone: {model_name}")
    print(f"Train size: {len(train_df)} | Val size: {len(val_df)}")
    print(f"Labels: {label2id}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_enc, train_labels = encode_dataset(train_df, tokenizer, max_length=max_length)
    val_enc, val_labels = encode_dataset(val_df, tokenizer, max_length=max_length)

    train_dataset = ParagraphDataset(train_enc, train_labels)
    val_dataset = ParagraphDataset(val_enc, val_labels)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
    )

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=20,
        learning_rate=learning_rate,
        warmup_ratio=0.1,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1_macro",
        greater_is_better=True,
        report_to="none",
        save_total_limit=2,
        use_cpu=use_cpu,
        dataloader_pin_memory=not use_cpu,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = logits.argmax(axis=-1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average="macro", zero_division=0
        )
        f1_weighted = precision_recall_fscore_support(
            labels, preds, average="weighted", zero_division=0
        )[2]
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1_macro": f1,
            "f1_weighted": f1_weighted,
            "precision_macro": precision,
            "recall_macro": recall,
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    print("Starting training...")
    trainer.train()
    print("Training complete")

    eval_metrics = trainer.evaluate(eval_dataset=val_dataset)
    predictions = trainer.predict(val_dataset)
    pred_ids = predictions.predictions.argmax(axis=-1)

    labels_sorted = [label for label, _idx in sorted(label2id.items(), key=lambda x: x[1])]
    cls_report = classification_report(
        val_labels,
        pred_ids,
        labels=list(range(len(labels_sorted))),
        target_names=labels_sorted,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(val_labels, pred_ids, labels=list(range(len(labels_sorted))))

    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    with open(out_dir / "label2id.json", "w", encoding="utf8") as f:
        json.dump(label2id, f, ensure_ascii=False, indent=2)

    training_summary = {
        "model_name": model_name,
        "max_length": max_length,
        "train_size": len(train_df),
        "val_size": len(val_df),
        "labels": label2id,
        "eval": {k: float(v) for k, v in eval_metrics.items() if isinstance(v, (int, float))},
        "classification_report": cls_report,
        "confusion_matrix": cm.tolist(),
    }

    with open(out_dir / "metrics.json", "w", encoding="utf8") as f:
        json.dump(training_summary, f, ensure_ascii=False, indent=2)

    print(f"Saved model and metrics to {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RoBERTa model for math paragraph extraction")
    parser.add_argument("--train-csv", default="data/train.csv", help="Path to training CSV")
    parser.add_argument("--val-csv", default="data/val.csv", help="Optional path to validation CSV")
    parser.add_argument("--out-dir", default="model", help="Output directory for model")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME, help="HF model id (default: roberta-base)")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--no-balance", action="store_true", help="Disable oversampling for class balance")
    parser.add_argument("--use-cpu", action="store_true", help="Force CPU training mode")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    val_csv = Path(args.val_csv)
    if not val_csv.exists():
        val_csv = None

    train_model(
        train_csv=Path(args.train_csv),
        out_dir=Path(args.out_dir),
        model_name=args.model_name,
        val_csv=val_csv,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        balance_train=not args.no_balance,
        use_cpu=args.use_cpu,
    )
