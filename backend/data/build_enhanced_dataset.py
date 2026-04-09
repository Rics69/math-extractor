import argparse
import csv
import random
import re
from pathlib import Path
from typing import Dict, List

LABELS = ["THEOREM", "PROOF", "FORMULA", "OTHER"]

EN_RESOURCES = {
    "theorem_templates": [
        "Theorem {idx}. Let {obj} be {property}. Then {claim}.",
        "Lemma {idx}. Assume {assumption}. Then {claim}.",
        "Proposition {idx}. For every {obj}, we have {claim}.",
        "Corollary {idx}. Under the hypotheses of Theorem {thm}, {claim}.",
        "Result {idx}. If {assumption}, then {claim}.",
    ],
    "proof_templates": [
        "Proof. Let {obj} be fixed. By {method}, we obtain {claim}. Hence proved.",
        "Proof. We argue by contradiction: assume {assumption}. This implies {claim}, impossible.",
        "Proof. Applying induction on {var}, the base case is immediate and the step yields {claim}.",
        "Proof. Using the estimate {formula}, we conclude {claim}.",
        "Demonstration. Combine Lemma {thm} with Theorem {idx} to obtain {claim}.",
    ],
    "formula_templates": [
        "$f({var}) = {a}{var}^2 + {b}{var} + {c}$.",
        "$\\int_0^1 {var}^{p} \\, d{var} = 1/({p}+1)$.",
        "$\\sum_{{n=1}}^N n^2 = N(N+1)(2N+1)/6$.",
        "$A = (a_{{ij}})_{{i,j=1}}^n$ and $\\det(A) = \\prod_i \\lambda_i$.",
        "$\\lim_{{{var}\\to0}} \\frac{{\\sin {var}}}{{{var}}} = 1$.",
        "$\\|{var}\\|_2 = \\sqrt{{{var}_1^2 + {var}_2^2 + \\cdots + {var}_n^2}}$.",
        "$x^2 + y^2 = 1$ and ${var} - y = 0$.",
    ],
    "other_templates": [
        "In {year}, {name} introduced a method for {topic}.",
        "Section {idx} summarizes background on {topic} and notation.",
        "We follow the terminology from {name} ({year}) throughout this paper.",
        "The experiments in this section compare runtime, stability, and memory usage.",
        "Appendix {letter} lists implementation details and preprocessing decisions.",
    ],
    "objects": [
        "a finite group G",
        "a compact metric space X",
        "a Hilbert space H",
        "a measurable function f",
        "a sequence (a_n)",
        "a symmetric matrix A",
        "a random variable X",
    ],
    "properties": [
        "non-empty and bounded",
        "complete",
        "sigma-finite",
        "positive semidefinite",
        "Lipschitz continuous",
        "integrable on [0,1]",
    ],
    "assumptions": [
        "f is continuous on [a,b]",
        "the sequence is Cauchy",
        "A is invertible",
        "the series converges absolutely",
        "the domain is compact",
        "the graph is connected",
    ],
    "claims": [
        "f has a fixed point",
        "the solution is unique",
        "the sequence converges",
        "A has only real eigenvalues",
        "the estimator is unbiased",
        "the bound is optimal up to constants",
    ],
    "methods": [
        "the triangle inequality",
        "Holder's inequality",
        "Jensen's inequality",
        "spectral decomposition",
        "compactness and continuity",
        "Fubini's theorem",
    ],
    "topics": [
        "functional analysis",
        "graph sparsification",
        "stochastic optimization",
        "algebraic topology",
        "measure concentration",
        "differential equations",
    ],
    "names": [
        "Andrew Wiles",
        "Emmy Noether",
        "David Hilbert",
        "Sofia Kovalevskaya",
        "Terence Tao",
        "Maryam Mirzakhani",
        "Bernhard Riemann",
    ],
}

RU_RESOURCES = {
    "theorem_templates": [
        "Теорема {idx}. Пусть {obj} {property}. Тогда {claim}.",
        "Лемма {idx}. Предположим, что {assumption}. Тогда {claim}.",
        "Предложение {idx}. Для всякого {obj} выполнено: {claim}.",
        "Следствие {idx}. При условиях Теоремы {thm} верно, что {claim}.",
        "Утверждение {idx}. Если {assumption}, то {claim}.",
    ],
    "proof_templates": [
        "Доказательство. Зафиксируем {obj}. Используя {method}, получаем {claim}.",
        "Доказательство. Рассуждая от противного, предположим, что {assumption}. Тогда {claim}, что невозможно.",
        "Доказательство. Применим индукцию по {var}; шаг индукции дает {claim}.",
        "Доказательство. Из оценки {formula} следует, что {claim}.",
        "Обоснование. Совместив Лемму {thm} и Теорему {idx}, получаем {claim}.",
    ],
    "formula_templates": [
        "Ключевая формула: $f({var}) = {a}{var}^2 + {b}{var} + {c}$.",
        "Получаем равенство $\\int_0^1 {var}^{p} \\, d{var} = 1/({p}+1)$.",
        "Используем запись $\\sum_{{n=1}}^N n^2 = N(N+1)(2N+1)/6$.",
        "Положим $A = (a_{{ij}})_{{i,j=1}}^n$ и $\\det(A) = \\prod_i \\lambda_i$.",
        "Предел имеет вид $\\lim_{{{var}\\to0}} \\frac{{\\sin {var}}}{{{var}}} = 1$.",
        "Норма задается как $\\|{var}\\|_2 = \\sqrt{{{var}_1^2 + {var}_2^2 + \\cdots + {var}_n^2}}$.",
        "Рассмотрим систему $x^2 + y^2 = 1$ и ${var} - y = 0$.",
    ],
    "other_templates": [
        "В {year} году {name} предложил метод для задачи в области {topic}.",
        "Раздел {idx} содержит обозначения и обзор по теме {topic}.",
        "В статье используется терминология из работы {name} ({year}).",
        "Эксперименты в этом разделе сравнивают время работы, устойчивость и память.",
        "Приложение {letter} содержит детали реализации и предобработки.",
    ],
    "objects": [
        "конечного графа G",
        "компактного метрического пространства X",
        "гильбертова пространства H",
        "измеримой функции f",
        "последовательности (a_n)",
        "симметричной матрицы A",
        "случайной величины X",
    ],
    "properties": [
        "непусто и ограничено",
        "полно",
        "σ-конечно",
        "положительно полуопределено",
        "липшицево",
        "интегрируемо на [0,1]",
    ],
    "assumptions": [
        "f непрерывна на [a,b]",
        "последовательность фундаментальна",
        "матрица A обратима",
        "ряд сходится абсолютно",
        "область компактна",
        "граф связен",
    ],
    "claims": [
        "f имеет неподвижную точку",
        "решение единственно",
        "последовательность сходится",
        "матрица A имеет только вещественные собственные значения",
        "оценка является несмещенной",
        "оценка оптимальна с точностью до констант",
    ],
    "methods": [
        "неравенство треугольника",
        "неравенство Гёльдера",
        "неравенство Йенсена",
        "спектральное разложение",
        "компактность и непрерывность",
        "теорема Фубини",
    ],
    "topics": [
        "функционального анализа",
        "разреживания графов",
        "стохастической оптимизации",
        "алгебраической топологии",
        "концентрации меры",
        "дифференциальных уравнений",
    ],
    "names": [
        "Андрей Колмогоров",
        "Эмми Нётер",
        "Давид Гильберт",
        "Софья Ковалевская",
        "Теренс Тао",
        "Марьям Мирзахани",
        "Бернхард Риман",
    ],
}

RESOURCES_BY_LANG = {"en": EN_RESOURCES, "ru": RU_RESOURCES}


def fill(template: str, idx: int, rng: random.Random, lang: str) -> str:
    resources = RESOURCES_BY_LANG[lang]
    return template.format(
        idx=idx,
        thm=max(1, idx - 1),
        obj=rng.choice(resources["objects"]),
        property=rng.choice(resources["properties"]),
        assumption=rng.choice(resources["assumptions"]),
        claim=rng.choice(resources["claims"]),
        method=rng.choice(resources["methods"]),
        var=rng.choice(["x", "t", "u", "z"]),
        a=rng.randint(1, 8),
        b=rng.randint(1, 10),
        c=rng.randint(0, 12),
        p=rng.randint(2, 6),
        year=rng.randint(1850, 2026),
        name=rng.choice(resources["names"]),
        topic=rng.choice(resources["topics"]),
        letter=rng.choice(["A", "B", "C", "D"]),
        formula=rng.choice(
            [
                r"$\\|x-y\\| \\leq \\|x-z\\| + \\|z-y\\|$",
                r"$\\sum_{k=1}^n a_k b_k \\leq (\\sum a_k^2)^{1/2}(\\sum b_k^2)^{1/2}$",
                r"$f(x+h)-f(x)=f'(x)h+o(h)$",
            ]
        ),
    )


def build_rows(samples_per_label: int, seed: int, theoremkb_links: Path | None, language: str) -> List[Dict[str, str]]:
    rng = random.Random(seed)
    rows: List[Dict[str, str]] = []

    language_modes = ["en", "ru"] if language == "mixed" else [language]

    for label in LABELS:
        for idx in range(1, samples_per_label + 1):
            lang = language_modes[(idx - 1) % len(language_modes)]
            resources = RESOURCES_BY_LANG[lang]
            template_map = {
                "THEOREM": resources["theorem_templates"],
                "PROOF": resources["proof_templates"],
                "FORMULA": resources["formula_templates"],
                "OTHER": resources["other_templates"],
            }
            template = rng.choice(template_map[label])
            rows.append({"text": fill(template, idx, rng, lang), "label": label})

    if theoremkb_links and theoremkb_links.exists() and language != "ru":
        with open(theoremkb_links, "r", encoding="utf8") as f:
            reader = csv.DictReader(f)
            urls = [row["urls"] for row in reader if row.get("urls")]

        sampled = urls[: min(500, len(urls))]
        for url in sampled:
            arxiv_id = url.rstrip("/").split("/")[-1]
            year_match = re.match(r"(\d{2})(\d{2})", arxiv_id.replace(".", "")[:4])
            if year_match:
                year = int(f"20{year_match.group(1)}")
            else:
                year = rng.randint(1991, 2026)

            if language == "mixed" and rng.random() < 0.5:
                text = (
                    f"Связанная работа включает arXiv:{arxiv_id}. В {year} году это направление "
                    f"улучшило результаты в области {rng.choice(RU_RESOURCES['topics'])}."
                )
            else:
                text = (
                    f"Related work includes arXiv:{arxiv_id}. In {year}, this line of work improved "
                    f"results on {rng.choice(EN_RESOURCES['topics'])}."
                )
            rows.append({"text": text, "label": "OTHER"})

    rng.shuffle(rows)
    return rows


def split_stratified(rows: List[Dict[str, str]], val_ratio: float, seed: int) -> tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    rng = random.Random(seed)
    by_label: Dict[str, List[Dict[str, str]]] = {label: [] for label in LABELS}
    for row in rows:
        by_label.setdefault(row["label"], []).append(row)

    train_rows: List[Dict[str, str]] = []
    val_rows: List[Dict[str, str]] = []

    for label, items in by_label.items():
        rng.shuffle(items)
        val_size = max(1, int(len(items) * val_ratio))
        val_rows.extend(items[:val_size])
        train_rows.extend(items[val_size:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    return train_rows, val_rows


def write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate enhanced synthetic dataset for theorem/proof/formula extraction")
    parser.add_argument("--samples-per-label", type=int, default=800)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--language", choices=["en", "ru", "mixed"], default="en")
    parser.add_argument("--train-out", type=Path, default=Path("train.csv"))
    parser.add_argument("--val-out", type=Path, default=Path("val.csv"))
    parser.add_argument("--theoremkb-links", type=Path, default=None)
    args = parser.parse_args()

    rows = build_rows(
        samples_per_label=args.samples_per_label,
        seed=args.seed,
        theoremkb_links=args.theoremkb_links,
        language=args.language,
    )
    train_rows, val_rows = split_stratified(rows, val_ratio=args.val_ratio, seed=args.seed)

    write_csv(args.train_out, train_rows)
    write_csv(args.val_out, val_rows)

    print(f"Generated dataset: language={args.language} train={len(train_rows)} val={len(val_rows)}")
    for label in LABELS:
        print(
            f"{label}: train={sum(1 for row in train_rows if row['label'] == label)} "
            f"val={sum(1 for row in val_rows if row['label'] == label)}"
        )


if __name__ == "__main__":
    main()
