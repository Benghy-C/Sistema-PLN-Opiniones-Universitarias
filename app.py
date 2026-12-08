import json
import os
from pathlib import Path

import torch
import torch.nn as nn
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from transformers import BertModel, BertPreTrainedModel, BertTokenizerFast


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "modelo_mbert_sentimiento_categoria"
FRONTEND_DIR = BASE_DIR / "frontend"
MODEL_MAX_TOKENS = 128


class BertForSentimentAndCategory(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.bert = BertModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.sentiment_classifier = nn.Linear(config.hidden_size, 2)
        self.category_classifier = nn.Linear(config.hidden_size, 3)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        pooled_output = self.dropout(outputs.pooler_output)
        sentiment_logits = self.sentiment_classifier(pooled_output)
        category_logits = self.category_classifier(pooled_output)
        return {
            "sentiment_logits": sentiment_logits,
            "category_logits": category_logits,
        }


def load_label_maps():
    label_path = MODEL_DIR / "label_maps.json"
    with label_path.open("r", encoding="utf-8") as file:
        label_maps = json.load(file)
    return (
        label_maps["sentiment_id_to_label"],
        label_maps["category_id_to_label"],
    )


app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
CORS(app)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = None
model = None
sentiment_labels = None
category_labels = None


def load_model_resources():
    global tokenizer, model, sentiment_labels, category_labels

    if model is not None and tokenizer is not None:
        return

    tokenizer = BertTokenizerFast.from_pretrained(str(MODEL_DIR))
    model = BertForSentimentAndCategory.from_pretrained(str(MODEL_DIR))
    model.to(device)
    model.eval()
    sentiment_labels, category_labels = load_label_maps()


load_model_resources()


@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()

    if not text:
        return jsonify({"error": "Debe ingresar una opinion para analizar."}), 400

    try:
        load_model_resources()
    except Exception:
        return jsonify({"error": "No se pudo cargar el modelo local."}), 503

    input_token_count = len(
        tokenizer.encode(text, add_special_tokens=True, truncation=False)
    )
    was_truncated = input_token_count > MODEL_MAX_TOKENS

    encoded = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=MODEL_MAX_TOKENS,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.no_grad():
        outputs = model(**encoded)
        sentiment_probs = torch.softmax(outputs["sentiment_logits"], dim=1)[0]
        category_probs = torch.softmax(outputs["category_logits"], dim=1)[0]

    sentiment_id = int(torch.argmax(sentiment_probs).item())
    category_id = int(torch.argmax(category_probs).item())

    return jsonify(
        {
            "text": text,
            "sentiment": sentiment_labels[str(sentiment_id)],
            "sentiment_confidence": round(float(sentiment_probs[sentiment_id]) * 100, 2),
            "sentiment_probabilities": {
                sentiment_labels[str(index)]: round(float(probability) * 100, 2)
                for index, probability in enumerate(sentiment_probs)
            },
            "category": category_labels[str(category_id)],
            "category_confidence": round(float(category_probs[category_id]) * 100, 2),
            "category_probabilities": {
                category_labels[str(index)]: round(float(probability) * 100, 2)
                for index, probability in enumerate(category_probs)
            },
            "input_token_count": input_token_count,
            "max_tokens": MODEL_MAX_TOKENS,
            "truncated": was_truncated,
            "warning": (
                "El texto supero el limite de tokens del modelo; solo se analizaron "
                f"los primeros {MODEL_MAX_TOKENS} tokens."
                if was_truncated
                else None
            ),
        }
    )


@app.get("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "device": str(device),
            "model_loaded": model is not None and tokenizer is not None,
            "max_tokens": MODEL_MAX_TOKENS,
        }
    )


if __name__ == "__main__":
    debug_mode = os.getenv("FLASK_DEBUG", "0") == "1"
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    app.run(host=host, port=port, debug=debug_mode)
