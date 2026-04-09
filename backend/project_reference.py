import json
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent
TABLES_FILE = BASE_DIR / "model" / "comparison_tables.json"


def _load_tables() -> Dict[str, Any]:
    if TABLES_FILE.exists():
        with open(TABLES_FILE, "r", encoding="utf8") as f:
            return json.load(f)

    return {
        "generated_at": None,
        "benchmark_note": "Сравнительные таблицы ещё не сгенерированы. Запустите backend/generate_project_tables.py.",
        "benchmark_size": 0,
        "benchmark_labels": {},
        "method_comparison": [],
        "roberta_choice": [],
    }


def _pipeline_steps() -> List[Dict[str, str]]:
    return [
        {
            "title": "1. Разбор PDF",
            "details": "Из PDF извлекаются абзацы и сохраняется номер страницы для каждого текстового фрагмента.",
        },
        {
            "title": "2. Классификация текста",
            "details": "Каждый абзац кодируется токенизатором и проходит через fine-tuned RoBERTa-классификатор.",
        },
        {
            "title": "3. Структурные правила",
            "details": "Поверх модели применяются правила для ключевых слов theorem/proof/formula и их русскоязычных аналогов.",
        },
        {
            "title": "4. Извлечение сущностей",
            "details": "Имена и даты извлекаются через spaCy и дополнительные регулярные выражения для англо- и русскоязычных шаблонов.",
        },
        {
            "title": "5. Визуальный анализ формул",
            "details": "Отдельный модуль анализирует строки PDF как визуальные регионы, находит bbox формул и вырезает PNG-превью.",
        },
        {
            "title": "6. Сборка JSON",
            "details": "Результаты агрегируются по разделам theorems/proofs/formulas/other/entities/visual_formulas и дополняются метриками.",
        },
    ]


def _json_building_steps() -> List[str]:
    return [
        "backend/pdf_processing.py -> разбивает PDF на абзацы и сохраняет page/text.",
        "backend/model.py -> получает logits модели, confidence и итоговый label.",
        "backend/model.py -> добавляет entities и rule_applied.",
        "backend/formula_vision.py -> формирует visual_formulas с bbox и image_data_uri.",
        "backend/model.py -> связывает визуальные формулы с текстовыми formula-абзацами.",
        "backend/app.py -> добавляет filename, inference_time_sec и возвращает единый JSON клиенту.",
    ]


def _json_example() -> Dict[str, Any]:
    return {
        "theorems": [
            {
                "page": 2,
                "text": "Теорема 1. Пусть оператор T компактен. Тогда спектр дискретен.",
                "label": "THEOREM",
                "model_label": "THEOREM",
                "confidence": 0.9724,
                "entities": [],
                "rule_applied": "theorem_keyword",
            }
        ],
        "proofs": [
            {
                "page": 2,
                "text": "Доказательство. Зафиксируем x и применим компактность оператора.",
                "label": "PROOF",
                "model_label": "PROOF",
                "confidence": 0.9551,
                "entities": [],
                "rule_applied": "proof_keyword",
            }
        ],
        "formulas": [
            {
                "page": 3,
                "text": "λ_n(T) -> 0, n -> ∞.",
                "label": "FORMULA",
                "model_label": "FORMULA",
                "confidence": 0.9412,
                "entities": [],
                "rule_applied": "formula_pattern",
                "formula_asset": {
                    "id": "formula-p3-0",
                    "page": 3,
                    "text": "λ_n(T) -> 0",
                    "visual_confidence": 0.93,
                    "image_data_uri": "data:image/png;base64,...",
                    "image_width": 420,
                    "image_height": 108,
                    "bbox": {
                        "x0": 114.2,
                        "y0": 328.5,
                        "x1": 366.7,
                        "y1": 389.2,
                        "width": 252.5,
                        "height": 60.7,
                    },
                },
            }
        ],
        "other": [
            {
                "page": 1,
                "text": "Введение содержит обзор литературы и постановку задачи.",
                "label": "OTHER",
                "model_label": "OTHER",
                "confidence": 0.9014,
                "entities": [],
                "rule_applied": "section_keyword",
            }
        ],
        "entities": [
            {
                "page": 1,
                "context": "В 2019 году Андрей Колмогоров ...",
                "entity": "2019",
                "entity_label": "DATE",
                "confidence": 0.9014,
            }
        ],
        "visual_formulas": [
            {
                "id": "formula-p3-0",
                "page": 3,
                "text": "λ_n(T) -> 0",
                "visual_confidence": 0.93,
                "image_data_uri": "data:image/png;base64,...",
                "image_width": 420,
                "image_height": 108,
                "bbox": {
                    "x0": 114.2,
                    "y0": 328.5,
                    "x1": 366.7,
                    "y1": 389.2,
                    "width": 252.5,
                    "height": 60.7,
                },
            }
        ],
        "metrics": {
            "model": "backend/model",
            "device": "cpu",
            "total_paragraphs": 24,
            "avg_confidence": 0.9312,
            "label_distribution": {
                "THEOREM": 4,
                "PROOF": 4,
                "FORMULA": 7,
                "OTHER": 9,
            },
            "avg_confidence_by_label": {
                "THEOREM": 0.96,
                "PROOF": 0.95,
                "FORMULA": 0.93,
                "OTHER": 0.89,
            },
            "rule_overrides": 6,
            "entities_total": 11,
            "visual_formulas_total": 7,
            "inference_time_sec": 1.34,
            "filename": "article.pdf",
        },
    }


def _graph_search() -> Dict[str, Any]:
    return {
        "summary": "Поиск по графу реализован на клиенте: строка запроса нормализуется, затем фильтруются узлы по title/text/page/type и сохраняются ближайшие связи для контекста.",
        "steps": [
            "Запрос переводится в lower-case и сравнивается с title, text и page каждого узла.",
            "Совпавшие узлы подсвечиваются и остаются в выборке.",
            "Для сохранения контекста остаются рёбра и соседние узлы на расстоянии 1 шага.",
            "После фильтрации граф заново подается в React Flow и может свободно перетаскиваться пользователем.",
        ],
    }


def _dataset_support() -> Dict[str, Any]:
    return {
        "summary": "В проект добавлены отдельные CSV для русского и смешанного корпуса, чтобы переобучить классификатор под русскоязычные публикации.",
        "files": [
            "backend/data/train_ru.csv",
            "backend/data/val_ru.csv",
            "backend/data/train_multilingual.csv",
            "backend/data/val_multilingual.csv",
        ],
        "retrain_command": (
            "python backend/training.py --train-csv backend/data/train_multilingual.csv "
            "--val-csv backend/data/val_multilingual.csv --out-dir backend/model"
        ),
    }


def get_project_reference() -> Dict[str, Any]:
    return {
        "tables": _load_tables(),
        "pipeline_steps": _pipeline_steps(),
        "json_building_steps": _json_building_steps(),
        "json_example": _json_example(),
        "graph_search": _graph_search(),
        "dataset_support": _dataset_support(),
    }
