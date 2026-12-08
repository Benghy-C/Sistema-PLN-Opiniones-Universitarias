import csv
import json
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "EduRABSA_Dataset"
    / "2_annotated_dataset_files"
    / "Annotation_raw_output"
)
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_CSV = OUTPUT_DIR / "edurabsa_sentimiento_categoria.csv"
OUTPUT_SUMMARY = OUTPUT_DIR / "edurabsa_multitask_summary.txt"

SOURCE_FILES = [
    RAW_DATA_DIR / "Train_validation_Merged_ASQE_N4000.json",
    RAW_DATA_DIR / "DEV_TEST_Merged_ASQE_N2500.json",
]

SENTIMENT_LABELS = {
    "Neg": {"sentiment_id": 0, "sentiment": "NEGATIVO"},
    "Pos": {"sentiment_id": 1, "sentiment": "POSITIVO"},
}

CATEGORY_LABELS = {
    "course review": {"category_id": 0, "category": "CURSO"},
    "teacher review": {"category_id": 1, "category": "DOCENCIA"},
    "university review": {"category_id": 2, "category": "UNIVERSIDAD"},
}


def load_json_records(path):
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for value in data.values():
            if isinstance(value, list):
                return value
        if all(isinstance(value, dict) for value in data.values()):
            return list(data.values())

    raise ValueError(f"No se pudo encontrar una lista de registros en: {path}")


def build_rows():
    rows = []
    skipped = Counter()

    for source_file in SOURCE_FILES:
        if not source_file.exists():
            raise FileNotFoundError(f"No existe el archivo requerido: {source_file}")

        records = load_json_records(source_file)

        for record in records:
            text = str(record.get("text", "")).strip()
            original_sentiment = str(record.get("overall_sentiment", "")).strip()
            review_type = str(record.get("type", "")).strip()

            if not text:
                skipped["texto_vacio"] += 1
                continue

            if original_sentiment not in SENTIMENT_LABELS:
                skipped[f"sentimiento_omitido_{original_sentiment or 'vacio'}"] += 1
                continue

            if review_type not in CATEGORY_LABELS:
                skipped[f"categoria_omitida_{review_type or 'vacia'}"] += 1
                continue

            sentiment_data = SENTIMENT_LABELS[original_sentiment]
            category_data = CATEGORY_LABELS[review_type]

            rows.append(
                {
                    "text": text,
                    "sentiment_id": sentiment_data["sentiment_id"],
                    "sentiment": sentiment_data["sentiment"],
                    "category_id": category_data["category_id"],
                    "category": category_data["category"],
                    "review_type": review_type,
                    "original_sentiment": original_sentiment,
                    "original_id": record.get("original_id", record.get("id", "")),
                    "source_file": source_file.name,
                }
            )

    return rows, skipped


def write_csv(rows):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "text",
        "sentiment_id",
        "sentiment",
        "category_id",
        "category",
        "review_type",
        "original_sentiment",
        "original_id",
        "source_file",
    ]

    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_summary(rows, skipped):
    sentiment_counts = Counter(row["sentiment"] for row in rows)
    category_counts = Counter(row["category"] for row in rows)
    cross_counts = Counter((row["category"], row["sentiment"]) for row in rows)

    lines = [
        "Resumen de conversion EduRABSA para modelo mBERT multitarea",
        "",
        f"Archivo generado: {OUTPUT_CSV}",
        f"Total de registros utiles: {len(rows)}",
        "",
        "Etiquetas de sentimiento:",
        "  0 = NEGATIVO",
        "  1 = POSITIVO",
        "",
        "Etiquetas de categoria:",
        "  0 = CURSO",
        "  1 = DOCENCIA",
        "  2 = UNIVERSIDAD",
        "",
        "Distribucion de sentimientos:",
    ]

    for label in ["NEGATIVO", "POSITIVO"]:
        lines.append(f"  {label}: {sentiment_counts[label]}")

    lines.extend(["", "Distribucion de categorias:"])
    for label in ["CURSO", "DOCENCIA", "UNIVERSIDAD"]:
        lines.append(f"  {label}: {category_counts[label]}")

    lines.extend(["", "Cruce categoria vs sentimiento:"])
    for category in ["CURSO", "DOCENCIA", "UNIVERSIDAD"]:
        for sentiment in ["NEGATIVO", "POSITIVO"]:
            lines.append(f"  {category} / {sentiment}: {cross_counts[(category, sentiment)]}")

    lines.extend(["", "Registros omitidos:"])
    if skipped:
        for reason, count in sorted(skipped.items()):
            lines.append(f"  {reason}: {count}")
    else:
        lines.append("  Ninguno")

    lines.extend(
        [
            "",
            "Nota etica:",
            "  Este proceso no modifica los textos ni las etiquetas originales del dataset.",
            "  Solo transforma los datos a un formato tabular CSV para facilitar el entrenamiento.",
        ]
    )

    return "\n".join(lines)


def main():
    rows, skipped = build_rows()
    write_csv(rows)

    summary = format_summary(rows, skipped)
    OUTPUT_SUMMARY.write_text(summary, encoding="utf-8")

    print(summary)


if __name__ == "__main__":
    main()
