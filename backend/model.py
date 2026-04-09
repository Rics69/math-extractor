import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import spacy
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as transformers_logging

try:
    from huggingface_hub.utils import disable_progress_bars
except ImportError:
    disable_progress_bars = None

try:
    from .formula_vision import detect_formula_regions
    from .pdf_processing import extract_paragraphs_from_pdf
except ImportError:
    from formula_vision import detect_formula_regions
    from pdf_processing import extract_paragraphs_from_pdf

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path((BASE_DIR / "model").resolve())
METRICS_FILE = MODEL_DIR / "metrics.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if disable_progress_bars is not None:
    disable_progress_bars()
transformers_logging.disable_progress_bar()

THEOREM_PATTERN = re.compile(
    r"^\s*(?:theorem|lemma|corollary|proposition|claim|result|statement|observation|"
    r"теорема|лемма|следствие|предложение|утверждение|результат)\b",
    re.IGNORECASE,
)
PROOF_PATTERN = re.compile(
    r"^\s*(?:proof|demonstration|argument|justification|indeed|"
    r"доказательство|обоснование|вывод|пояснение)\b",
    re.IGNORECASE,
)
OTHER_SECTION_PATTERN = re.compile(
    r"^\s*(?:section|appendix|introduction|abstract|references|background|related work|"
    r"введение|аннотация|литература|раздел|приложение|заключение)\b",
    re.IGNORECASE,
)
YEAR_PATTERN = re.compile(r"\b(18\d{2}|19\d{2}|20\d{2}|21\d{2})\b")
DATE_PATTERN = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?|янв(?:аря)?|фев(?:раля)?|марта|апреля|мая|июня|июля|авг(?:уста)?|"
    r"сентября|октября|ноября|декабря)\s+\d{1,2},?\s+\d{4}\b",
    re.IGNORECASE,
)
NAME_PATTERN = re.compile(r"\b[A-ZА-ЯЁ][a-zа-яё]+(?:\s+[A-ZА-ЯЁ][a-zа-яё]+)+\b")

FORMULA_PATTERNS = [
    re.compile(r"\\(?:frac|sum|int|prod|sqrt|begin|end|alpha|beta|gamma|lambda|pi|lim)"),
    re.compile(r"\$[^$]{2,}\$"),
    re.compile(r"\b[A-Za-zА-Яа-яЁё]\s*=\s*[^\n]{2,}"),
    re.compile(r"[=<>\^_∑∫√∞≈≠≤≥]"),
    re.compile(r"\b(?:sin|cos|tan|log|ln|exp|det|lim|max|min)\s*\(", re.IGNORECASE),
]


def _load_nlp() -> Any:
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        return spacy.blank("en")


def _load_label_maps(model: AutoModelForSequenceClassification) -> Tuple[Dict[str, int], Dict[int, str]]:
    label2id_path = MODEL_DIR / "label2id.json"
    if label2id_path.exists():
        with open(label2id_path, "r", encoding="utf8") as f:
            label2id = json.load(f)
        id2label = {v: k for k, v in label2id.items()}
        return label2id, id2label

    if model.config.label2id and model.config.id2label:
        label2id = {k: int(v) if isinstance(v, str) and v.isdigit() else v for k, v in model.config.label2id.items()}
        id2label = {
            int(k) if isinstance(k, str) and k.isdigit() else k: v
            for k, v in model.config.id2label.items()
        }
        return label2id, id2label

    default = {"THEOREM": 0, "PROOF": 1, "FORMULA": 2, "OTHER": 3}
    return default, {v: k for k, v in default.items()}


def _formula_signal_score(text: str) -> int:
    return sum(1 for pattern in FORMULA_PATTERNS if pattern.search(text))


def _apply_structural_rules(text: str, predicted_label: str, confidence: float) -> Tuple[str, float, str | None]:
    formula_score = _formula_signal_score(text)
    if THEOREM_PATTERN.search(text):
        return "THEOREM", max(confidence, 0.9), "theorem_keyword"
    if PROOF_PATTERN.search(text):
        return "PROOF", max(confidence, 0.9), "proof_keyword"
    if formula_score >= 2:
        return "FORMULA", max(confidence, 0.87), "formula_pattern"
    if OTHER_SECTION_PATTERN.search(text) and formula_score == 0:
        return "OTHER", max(confidence, 0.82), "section_keyword"
    return predicted_label, confidence, None


def _extract_entities(text: str, nlp: Any) -> List[Dict[str, str]]:
    entities: List[Dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    doc = nlp(text)
    for ent in getattr(doc, "ents", []):
        if ent.label_ in {"PERSON", "DATE"}:
            key = (ent.text, ent.label_)
            if key not in seen:
                entities.append({"text": ent.text, "label": ent.label_})
                seen.add(key)

    for match in DATE_PATTERN.findall(text):
        key = (match, "DATE")
        if key not in seen:
            entities.append({"text": match, "label": "DATE"})
            seen.add(key)

    for match in YEAR_PATTERN.findall(text):
        key = (match, "DATE")
        if key not in seen:
            entities.append({"text": match, "label": "DATE"})
            seen.add(key)

    for match in NAME_PATTERN.findall(text):
        key = (match, "PERSON")
        if key not in seen:
            entities.append({"text": match, "label": "PERSON"})
            seen.add(key)

    return entities


def _normalize_match_text(text: str) -> str:
    lowered = text.lower().replace("ё", "е")
    lowered = re.sub(r"\s+", " ", lowered)
    lowered = re.sub(r"[^0-9a-zа-я=+\-*/^_(){}\[\]<>.,∑∫√∞≈≠≤≥ ]+", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def _token_overlap_score(left: str, right: str) -> float:
    left_tokens = {token for token in _normalize_match_text(left).split() if len(token) > 1}
    right_tokens = {token for token in _normalize_match_text(right).split() if len(token) > 1}
    if not left_tokens or not right_tokens:
        return 0.0
    common = left_tokens & right_tokens
    return len(common) / max(min(len(left_tokens), len(right_tokens)), 1)


def _link_visual_formulas(classified: List[Dict[str, Any]], visual_formulas: List[Dict[str, Any]]) -> None:
    formula_items = [item for item in classified if item["label"] == "FORMULA"]
    used_visual_ids: set[str] = set()

    for formula in formula_items:
        best_visual: Dict[str, Any] | None = None
        best_score = -1.0

        for visual in visual_formulas:
            if visual["page"] != formula["page"] or visual["id"] in used_visual_ids:
                continue
            overlap = _token_overlap_score(formula["text"], visual.get("text", ""))
            if overlap > best_score:
                best_score = overlap
                best_visual = visual

        if best_visual is None:
            same_page = [visual for visual in visual_formulas if visual["page"] == formula["page"] and visual["id"] not in used_visual_ids]
            if len(same_page) == 1:
                best_visual = same_page[0]

        if best_visual is None:
            formula["formula_asset"] = None
            continue

        used_visual_ids.add(best_visual["id"])
        formula["formula_asset"] = {
            "id": best_visual["id"],
            "page": best_visual["page"],
            "text": best_visual.get("text", ""),
            "visual_confidence": best_visual.get("visual_confidence", 0.0),
            "image_data_uri": best_visual.get("image_data_uri"),
            "image_width": best_visual.get("image_width"),
            "image_height": best_visual.get("image_height"),
            "bbox": best_visual.get("bbox"),
        }


try:
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR), local_files_only=True)
except Exception as exc:
    raise RuntimeError(
        f"Could not load local model from '{MODEL_DIR}'. "
        "Train the RoBERTa model first using backend/training.py."
    ) from exc

model.to(DEVICE)
model.eval()
label2id, id2label = _load_label_maps(model)
nlp = _load_nlp()


@torch.no_grad()
def classify_paragraphs(
    paragraphs: List[Dict[str, Any]],
    batch_size: int = 8,
    apply_rules: bool = True,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    if not paragraphs:
        return results

    for start in range(0, len(paragraphs), batch_size):
        batch = paragraphs[start : start + batch_size]
        texts = [item["text"] for item in batch]
        encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=384,
            return_tensors="pt",
        )
        encodings = {k: v.to(DEVICE) for k, v in encodings.items()}

        outputs = model(**encodings)
        probs = torch.softmax(outputs.logits, dim=-1)
        pred_ids = probs.argmax(dim=-1).tolist()
        confidences = probs.max(dim=-1).values.tolist()

        for paragraph, label_id, conf in zip(batch, pred_ids, confidences):
            model_label = id2label.get(label_id, "OTHER")
            final_label = model_label
            final_conf = float(conf)
            rule = None
            if apply_rules:
                final_label, final_conf, rule = _apply_structural_rules(paragraph["text"], model_label, float(conf))

            entities = _extract_entities(paragraph["text"], nlp)
            results.append(
                {
                    "page": paragraph["page"],
                    "text": paragraph["text"],
                    "label": final_label,
                    "model_label": model_label,
                    "confidence": round(float(final_conf), 4),
                    "entities": entities,
                    "rule_applied": rule,
                }
            )

    return results


def classify_text_samples(texts: List[str], apply_rules: bool = True, batch_size: int = 8) -> List[Dict[str, Any]]:
    paragraphs = [{"page": 1, "text": text} for text in texts]
    return classify_paragraphs(paragraphs, batch_size=batch_size, apply_rules=apply_rules)


def _summarize_metrics(classified: List[Dict[str, Any]], visual_formulas_total: int = 0) -> Dict[str, Any]:
    if not classified:
        return {
            "model": model.config._name_or_path,
            "device": str(DEVICE),
            "total_paragraphs": 0,
            "avg_confidence": 0.0,
            "label_distribution": {},
            "avg_confidence_by_label": {},
            "rule_overrides": 0,
            "entities_total": 0,
            "visual_formulas_total": visual_formulas_total,
        }

    label_distribution: Dict[str, int] = {}
    conf_by_label: Dict[str, List[float]] = {}
    rule_overrides = 0
    entities_total = 0

    for row in classified:
        label = row["label"]
        conf = float(row["confidence"])
        label_distribution[label] = label_distribution.get(label, 0) + 1
        conf_by_label.setdefault(label, []).append(conf)
        if row.get("rule_applied"):
            rule_overrides += 1
        entities_total += len(row.get("entities", []))

    return {
        "model": model.config._name_or_path,
        "device": str(DEVICE),
        "total_paragraphs": len(classified),
        "avg_confidence": round(sum(float(row["confidence"]) for row in classified) / len(classified), 4),
        "label_distribution": label_distribution,
        "avg_confidence_by_label": {
            label: round(sum(values) / len(values), 4)
            for label, values in conf_by_label.items()
        },
        "rule_overrides": rule_overrides,
        "entities_total": entities_total,
        "visual_formulas_total": visual_formulas_total,
    }


def get_training_metrics() -> Dict[str, Any]:
    if not METRICS_FILE.exists():
        return {
            "available": False,
            "message": f"Training metrics not found at '{METRICS_FILE}'. Train model to generate it.",
        }

    with open(METRICS_FILE, "r", encoding="utf8") as f:
        metrics = json.load(f)
    return {"available": True, **metrics}


def analyze_pdf(path: str) -> Dict[str, Any]:
    paragraphs = extract_paragraphs_from_pdf(path)
    classified = classify_paragraphs(paragraphs)

    try:
        visual_formulas = detect_formula_regions(path)
    except Exception:
        visual_formulas = []

    _link_visual_formulas(classified, visual_formulas)

    grouped: Dict[str, Any] = {
        "theorems": [item for item in classified if item["label"] == "THEOREM"],
        "proofs": [item for item in classified if item["label"] == "PROOF"],
        "formulas": [item for item in classified if item["label"] == "FORMULA"],
        "other": [item for item in classified if item["label"] == "OTHER"],
    }

    names_and_dates = []
    for item in classified:
        for entity in item["entities"]:
            if entity["label"] in {"PERSON", "DATE"}:
                names_and_dates.append(
                    {
                        "page": item["page"],
                        "context": item["text"][:220],
                        "entity": entity["text"],
                        "entity_label": entity["label"],
                        "confidence": item["confidence"],
                    }
                )

    grouped["entities"] = names_and_dates
    grouped["visual_formulas"] = visual_formulas
    grouped["metrics"] = _summarize_metrics(classified, visual_formulas_total=len(visual_formulas))
    return grouped
