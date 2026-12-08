import argparse
import csv
import json
import math
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import BertModel, BertPreTrainedModel, BertTokenizerFast, get_linear_schedule_with_warmup


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "processed" / "edurabsa_sentimiento_categoria.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "training"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "modelo_mbert_sentimiento_categoria"

SENTIMENT_ID_TO_LABEL = {"0": "NEGATIVO", "1": "POSITIVO"}
CATEGORY_ID_TO_LABEL = {"0": "CURSO", "1": "DOCENCIA", "2": "UNIVERSIDAD"}


class EduRABSAMultitaskDataset(Dataset):
    def __init__(self, encodings, sentiment_labels, category_labels):
        self.encodings = encodings
        self.sentiment_labels = sentiment_labels
        self.category_labels = category_labels

    def __len__(self):
        return len(self.sentiment_labels)

    def __getitem__(self, index):
        item = {
            key: torch.tensor(value[index])
            for key, value in self.encodings.items()
        }
        item["labels_sentiment"] = torch.tensor(self.sentiment_labels[index], dtype=torch.long)
        item["labels_category"] = torch.tensor(self.category_labels[index], dtype=torch.long)
        return item


class BertForSentimentAndCategory(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.bert = BertModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.sentiment_classifier = nn.Linear(config.hidden_size, 2)
        self.category_classifier = nn.Linear(config.hidden_size, 3)
        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels_sentiment=None,
        labels_category=None,
    ):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        pooled_output = self.dropout(outputs.pooler_output)
        sentiment_logits = self.sentiment_classifier(pooled_output)
        category_logits = self.category_classifier(pooled_output)
        result = {
            "sentiment_logits": sentiment_logits,
            "category_logits": category_logits,
        }
        if labels_sentiment is not None and labels_category is not None:
            loss_function = nn.CrossEntropyLoss()
            result["loss"] = loss_function(sentiment_logits, labels_sentiment) + loss_function(category_logits, labels_category)
        return result


def parse_args():
    parser = argparse.ArgumentParser(
        description="Entrena y evalua el modelo mBERT multitarea para opiniones universitarias."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--base-model", default="bert-base-multilingual-cased")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--split-file", type=Path, default=None)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--save-model", action="store_true")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_dataset(path):
    with path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    required_columns = {"text", "sentiment_id", "sentiment", "category_id", "category"}
    missing_columns = required_columns.difference(rows[0].keys() if rows else [])
    if missing_columns:
        raise ValueError(f"Columnas faltantes en el dataset: {sorted(missing_columns)}")
    clean_rows = []
    for row in rows:
        text = row["text"].strip()
        if text:
            clean_rows.append(
                {
                    "text": text,
                    "sentiment_id": int(row["sentiment_id"]),
                    "sentiment": row["sentiment"],
                    "category_id": int(row["category_id"]),
                    "category": row["category"],
                }
            )
    if not clean_rows:
        raise ValueError("El dataset no contiene registros validos.")
    return clean_rows


def build_split(rows, test_size, seed):
    random_generator = random.Random(seed)
    groups = {}
    for index, row in enumerate(rows):
        key = f"{row['sentiment_id']}_{row['category_id']}"
        groups.setdefault(key, []).append(index)
    desired_test_total = math.ceil(len(rows) * test_size)
    quotas = {}
    fractional_parts = []
    for key, group_indices in groups.items():
        exact = len(group_indices) * test_size
        quota = math.floor(exact)
        quotas[key] = quota
        fractional_parts.append((exact - quota, key))
    remaining = desired_test_total - sum(quotas.values())
    for _, key in sorted(fractional_parts, reverse=True)[:remaining]:
        quotas[key] += 1
    train_indices = []
    test_indices = []
    for key, group_indices in groups.items():
        shuffled = list(group_indices)
        random_generator.shuffle(shuffled)
        test_count = quotas[key]
        test_indices.extend(shuffled[:test_count])
        train_indices.extend(shuffled[test_count:])
    train_indices.sort()
    test_indices.sort()
    train_rows = [rows[index] for index in train_indices]
    test_rows = [rows[index] for index in test_indices]
    return train_rows, test_rows, train_indices, test_indices


def load_split(rows, path):
    split = json.loads(path.read_text(encoding="utf-8"))
    train_indices = [int(index) for index in split["train_indices"]]
    test_indices = [int(index) for index in split["test_indices"]]
    train_rows = [rows[index] for index in train_indices]
    test_rows = [rows[index] for index in test_indices]
    return train_rows, test_rows, train_indices, test_indices


def tokenize_rows(tokenizer, rows, max_length):
    return tokenizer(
        [row["text"] for row in rows],
        truncation=True,
        padding=True,
        max_length=max_length,
    )


def build_dataset(tokenizer, rows, max_length):
    encodings = tokenize_rows(tokenizer, rows, max_length)
    sentiment_labels = [row["sentiment_id"] for row in rows]
    category_labels = [row["category_id"] for row in rows]
    return EduRABSAMultitaskDataset(encodings, sentiment_labels, category_labels)


def predict(model, dataset, batch_size, device, logging_steps=0):
    loader = DataLoader(dataset, batch_size=batch_size)
    sentiment_predictions = []
    category_predictions = []
    sentiment_true = []
    category_true = []
    model.to(device)
    model.eval()
    with torch.no_grad():
        for batch_index, batch in enumerate(loader, start=1):
            labels_sentiment = batch.pop("labels_sentiment")
            labels_category = batch.pop("labels_category")
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            sentiment_predictions.extend(torch.argmax(outputs["sentiment_logits"], dim=1).cpu().tolist())
            category_predictions.extend(torch.argmax(outputs["category_logits"], dim=1).cpu().tolist())
            sentiment_true.extend(labels_sentiment.tolist())
            category_true.extend(labels_category.tolist())
            if logging_steps > 0 and batch_index % logging_steps == 0:
                print(json.dumps({
                    "evaluation_batch": batch_index,
                    "evaluation_total_batches": len(loader),
                }, ensure_ascii=False))
    return sentiment_true, sentiment_predictions, category_true, category_predictions


def divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def build_confusion_matrix(true_values, predicted_values, label_count):
    matrix = [[0 for _ in range(label_count)] for _ in range(label_count)]
    for true_value, predicted_value in zip(true_values, predicted_values):
        matrix[true_value][predicted_value] += 1
    return matrix


def per_label_metrics(matrix, labels):
    total = sum(sum(row) for row in matrix)
    label_metrics = {}
    precision_values = []
    recall_values = []
    f1_values = []
    supports = []
    for index, label in enumerate(labels):
        true_positive = matrix[index][index]
        false_positive = sum(matrix[row_index][index] for row_index in range(len(labels)) if row_index != index)
        false_negative = sum(matrix[index][column_index] for column_index in range(len(labels)) if column_index != index)
        support = sum(matrix[index])
        precision = divide(true_positive, true_positive + false_positive)
        recall = divide(true_positive, true_positive + false_negative)
        f1 = divide(2 * precision * recall, precision + recall)
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)
        supports.append(support)
        label_metrics[label] = {
            "precision": round(float(precision), 6),
            "recall": round(float(recall), 6),
            "f1_score": round(float(f1), 6),
            "support": support,
        }
    weighted_precision = divide(sum(value * supports[index] for index, value in enumerate(precision_values)), total)
    weighted_recall = divide(sum(value * supports[index] for index, value in enumerate(recall_values)), total)
    weighted_f1 = divide(sum(value * supports[index] for index, value in enumerate(f1_values)), total)
    return label_metrics, {
        "macro_avg": {
            "precision": round(float(divide(sum(precision_values), len(labels))), 6),
            "recall": round(float(divide(sum(recall_values), len(labels))), 6),
            "f1_score": round(float(divide(sum(f1_values), len(labels))), 6),
            "support": total,
        },
        "weighted_avg": {
            "precision": round(float(weighted_precision), 6),
            "recall": round(float(weighted_recall), 6),
            "f1_score": round(float(weighted_f1), 6),
            "support": total,
        },
    }


def metric_block(true_values, predicted_values, labels, average):
    matrix = build_confusion_matrix(true_values, predicted_values, len(labels))
    correct = sum(matrix[index][index] for index in range(len(labels)))
    total = len(true_values)
    label_report, aggregate_report = per_label_metrics(matrix, labels)
    if average == "binary":
        selected = label_report[labels[1]]
        precision = selected["precision"]
        recall = selected["recall"]
        f1 = selected["f1_score"]
    else:
        precision = aggregate_report["macro_avg"]["precision"]
        recall = aggregate_report["macro_avg"]["recall"]
        f1 = aggregate_report["macro_avg"]["f1_score"]
    return {
        "accuracy": round(float(divide(correct, total)), 6),
        "precision": round(float(precision), 6),
        "recall": round(float(recall), 6),
        "f1_score": round(float(f1), 6),
        "classification_report": {
            **label_report,
            "accuracy": round(float(divide(correct, total)), 6),
            **aggregate_report,
        },
        "confusion_matrix": matrix,
    }


def evaluate_model(model, dataset, batch_size, logging_steps=0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sentiment_true, sentiment_pred, category_true, category_pred = predict(model, dataset, batch_size, device, logging_steps)
    return {
        "sentiment": metric_block(
            sentiment_true,
            sentiment_pred,
            [SENTIMENT_ID_TO_LABEL[str(index)] for index in range(2)],
            "binary",
        ),
        "category": metric_block(
            category_true,
            category_pred,
            [CATEGORY_ID_TO_LABEL[str(index)] for index in range(3)],
            "macro",
        ),
        "predictions": [
            {
                "sentiment_true": SENTIMENT_ID_TO_LABEL[str(sentiment_true[index])],
                "sentiment_predicted": SENTIMENT_ID_TO_LABEL[str(sentiment_pred[index])],
                "category_true": CATEGORY_ID_TO_LABEL[str(category_true[index])],
                "category_predicted": CATEGORY_ID_TO_LABEL[str(category_pred[index])],
            }
            for index in range(len(sentiment_true))
        ],
    }


def summarize_rows(rows):
    return {
        "total": len(rows),
        "sentiment": dict(Counter(row["sentiment"] for row in rows)),
        "category": dict(Counter(row["category"] for row in rows)),
        "cross": {
            f"{category}_{sentiment}": count
            for (category, sentiment), count in Counter((row["category"], row["sentiment"]) for row in rows).items()
        },
    }


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_predictions(path, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["sentiment_true", "sentiment_predicted", "category_true", "category_predicted"]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(predictions)


def save_model_artifacts(model, tokenizer, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        model.save_pretrained(output_dir, safe_serialization=True)
    except Exception:
        model.save_pretrained(output_dir, safe_serialization=False)
    tokenizer.save_pretrained(output_dir)
    write_json(
        output_dir / "label_maps.json",
        {
            "sentiment_id_to_label": SENTIMENT_ID_TO_LABEL,
            "category_id_to_label": CATEGORY_ID_TO_LABEL,
        },
    )


def train_model(model, train_dataset, test_dataset, args, artifacts_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    total_steps = max(1, int(len(train_loader) * args.epochs))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps,
    )
    history = []
    global_step = 0
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(int(args.epochs)):
        model.train()
        epoch_losses = []
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            epoch_losses.append(float(loss.detach().cpu()))
            if args.logging_steps > 0 and global_step % args.logging_steps == 0:
                print(json.dumps({
                    "step": global_step,
                    "epoch": epoch + 1,
                    "loss": round(float(np.mean(epoch_losses[-args.logging_steps:])), 6),
                }, ensure_ascii=False))
        evaluation = evaluate_model(model, test_dataset, args.batch_size, args.logging_steps)
        epoch_record = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "train_loss": round(float(np.mean(epoch_losses)), 6),
            "sentiment_accuracy": evaluation["sentiment"]["accuracy"],
            "sentiment_f1_score": evaluation["sentiment"]["f1_score"],
            "category_accuracy": evaluation["category"]["accuracy"],
            "category_f1_score": evaluation["category"]["f1_score"],
        }
        history.append(epoch_record)
        print(json.dumps(epoch_record, ensure_ascii=False))
    return history


def main():
    args = parse_args()
    set_seed(args.seed)
    run_name = args.run_name or datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    run_dir = args.output_dir / run_name
    artifacts_dir = run_dir / "artifacts"
    metrics_path = run_dir / "metrics.json"
    predictions_path = run_dir / "predictions.csv"
    split_path = run_dir / "split.json"

    rows = read_dataset(args.dataset)
    if args.split_file:
        train_rows, test_rows, train_indices, test_indices = load_split(rows, args.split_file)
    else:
        train_rows, test_rows, train_indices, test_indices = build_split(rows, args.test_size, args.seed)

    source_model = args.model_dir if args.eval_only else args.base_model
    tokenizer = BertTokenizerFast.from_pretrained(str(source_model))
    model = BertForSentimentAndCategory.from_pretrained(str(source_model))

    train_dataset = build_dataset(tokenizer, train_rows, args.max_length)
    test_dataset = build_dataset(tokenizer, test_rows, args.max_length)

    if not args.eval_only:
        history = train_model(model, train_dataset, test_dataset, args, artifacts_dir)
        write_json(run_dir / "training_history.json", history)

    evaluation = evaluate_model(model, test_dataset, args.batch_size, args.logging_steps)
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(args.dataset),
        "base_model": args.base_model,
        "model_source": str(source_model),
        "split_file": str(args.split_file) if args.split_file else None,
        "seed": args.seed,
        "test_size": args.test_size,
        "max_length": args.max_length,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "eval_only": args.eval_only,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "dataset_summary": summarize_rows(rows),
        "train_summary": summarize_rows(train_rows),
        "test_summary": summarize_rows(test_rows),
    }
    metrics = {
        "metadata": metadata,
        "sentiment": evaluation["sentiment"],
        "category": evaluation["category"],
    }

    write_json(metrics_path, metrics)
    write_json(split_path, {"train_indices": train_indices, "test_indices": test_indices})
    write_predictions(predictions_path, evaluation["predictions"])

    if args.save_model and not args.eval_only:
        final_model_dir = artifacts_dir / "model"
        save_model_artifacts(model, tokenizer, final_model_dir)

    print(json.dumps({
        "run_dir": str(run_dir),
        "metrics": str(metrics_path),
        "predictions": str(predictions_path),
        "sentiment_accuracy": metrics["sentiment"]["accuracy"],
        "sentiment_f1_score": metrics["sentiment"]["f1_score"],
        "category_accuracy": metrics["category"]["accuracy"],
        "category_f1_score": metrics["category"]["f1_score"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
