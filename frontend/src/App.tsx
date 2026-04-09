import React, { useEffect, useMemo, useState } from "react";
import {
    analyzePdf,
    fetchModelMetrics,
    fetchProjectReference,
    type AnalyzeResult,
    type ComparisonRow,
    type Paragraph,
    type ProjectReference,
    type TrainingMetrics,
} from "./api";
import KnowledgeGraph from "./KnowledgeGraph";
import "./App.css";

type ContentTabKey = "theorems" | "proofs" | "formulas" | "other" | "entities";
type ViewTabKey = "analysis" | "graph";

const LABEL_TITLE: Record<ContentTabKey, string> = {
    theorems: "Теоремы",
    proofs: "Доказательства",
    formulas: "Формулы",
    other: "Прочее",
    entities: "Имена и даты",
};

function formatPercent(value?: number) {
    return `${(((value ?? 0) as number) * 100).toFixed(1)}%`;
}

function formatSeconds(value?: number) {
    if (typeof value !== "number") {
        return "-";
    }
    return `${value.toFixed(2)} c`;
}

function BenchmarkTable({ title, rows, note }: { title: string; rows: ComparisonRow[]; note?: string }) {
    return (
        <article className="panel reference-panel reference-panel-wide">
            <div className="reference-head">
                <div>
                    <h3>{title}</h3>
                    {note && <p>{note}</p>}
                </div>
            </div>
            <div className="table-scroll">
                <table className="metrics-table">
                    <thead>
                        <tr>
                            <th>Подход</th>
                            <th>Precision</th>
                            <th>Recall</th>
                            <th>Macro-F1</th>
                            <th>Accuracy</th>
                            <th>Время/док.</th>
                        </tr>
                    </thead>
                    <tbody>
                        {rows.map((row) => (
                            <tr key={row.method} className={row.selected ? "selected-row" : undefined}>
                                <td>
                                    <strong>{row.method}</strong>
                                    <span className="table-note">{row.rationale}</span>
                                    <span className="table-source">Источник: {row.source}</span>
                                </td>
                                <td>{formatPercent(row.precision_macro)}</td>
                                <td>{formatPercent(row.recall_macro)}</td>
                                <td>{formatPercent(row.macro_f1)}</td>
                                <td>{formatPercent(row.accuracy)}</td>
                                <td>{formatSeconds(row.document_time_sec)}</td>
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div>
        </article>
    );
}

function App() {
    const [file, setFile] = useState<File | null>(null);
    const [loading, setLoading] = useState(false);
    const [result, setResult] = useState<AnalyzeResult | null>(null);
    const [trainingMetrics, setTrainingMetrics] = useState<TrainingMetrics | null>(null);
    const [projectReference, setProjectReference] = useState<ProjectReference | null>(null);
    const [error, setError] = useState<string | null>(null);
    const [activeTab, setActiveTab] = useState<ContentTabKey>("theorems");
    const [activeView, setActiveView] = useState<ViewTabKey>("analysis");

    useEffect(() => {
        fetchModelMetrics()
            .then((data) => setTrainingMetrics(data))
            .catch(() => {
                setTrainingMetrics({ available: false, message: "Метрики модели пока недоступны." });
            });

        fetchProjectReference()
            .then((data) => setProjectReference(data))
            .catch(() => {
                setProjectReference(null);
            });
    }, []);

    const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
        const selected = e.target.files?.[0] ?? null;
        setFile(selected);
        setResult(null);
        setError(null);
    };

    const handleSubmit = async () => {
        if (!file) return;
        setLoading(true);
        setError(null);
        try {
            const response = await analyzePdf(file);
            setResult(response);
            setActiveView("analysis");
            setActiveTab("theorems");
        } catch (e: unknown) {
            if (e instanceof Error) {
                setError(e.message);
            } else {
                setError("Непредвиденная ошибка");
            }
        } finally {
            setLoading(false);
        }
    };

    const tabCounters = useMemo(
        () => ({
            theorems: result?.theorems.length ?? 0,
            proofs: result?.proofs.length ?? 0,
            formulas: result?.formulas.length ?? 0,
            other: result?.other.length ?? 0,
            entities: result?.entities.length ?? 0,
        }),
        [result],
    );

    const renderParagraphList = (items: Paragraph[], showFormulaPreview = false) => (
        <ul className="results-list">
            {items.map((item, idx) => (
                <li key={`${item.page}-${idx}`} className="result-item">
                    <div className="result-head">
                        <span className="result-page">Страница {item.page}</span>
                        <span className="result-confidence">{(item.confidence * 100).toFixed(1)}%</span>
                    </div>
                    <p className="result-text">{item.text}</p>
                    {showFormulaPreview && item.formula_asset?.image_data_uri && (
                        <img
                            className="formula-preview"
                            src={item.formula_asset.image_data_uri}
                            alt={`Формула со страницы ${item.page}`}
                        />
                    )}
                    {item.rule_applied && <div className="result-tag">Правило: {item.rule_applied}</div>}
                    {showFormulaPreview && item.formula_asset?.bbox && (
                        <div className="result-subline">
                            bbox: {item.formula_asset.bbox.x0} / {item.formula_asset.bbox.y0} / {item.formula_asset.bbox.x1} / {item.formula_asset.bbox.y1}
                        </div>
                    )}
                    {item.entities.length > 0 && (
                        <div className="result-entities">
                            {item.entities.map((entity, i) => (
                                <span key={`${entity.text}-${i}`} className="entity-pill">
                                    {entity.text} ({entity.label})
                                </span>
                            ))}
                        </div>
                    )}
                </li>
            ))}
        </ul>
    );

    const renderEntityList = () => (
        <ul className="results-list">
            {(result?.entities ?? []).map((entity, idx) => (
                <li key={`${entity.page}-${entity.entity}-${idx}`} className="result-item">
                    <div className="result-head">
                        <span className="result-page">Страница {entity.page}</span>
                        <span className="result-confidence">{(entity.confidence * 100).toFixed(1)}%</span>
                    </div>
                    <p className="result-text">
                        {entity.entity} ({entity.entity_label})
                    </p>
                    <p className="result-context">{entity.context}</p>
                </li>
            ))}
        </ul>
    );

    const modelEval = trainingMetrics?.eval ?? {};
    const comparisonTables = projectReference?.tables;

    return (
        <div className="app">
            <div className="shell">
                <header className="header">
                    <h1>Извлечение структуры математических статей</h1>
                    <p>
                        Проект объединяет текстовую классификацию на базе RoBERTa, структурные правила и визуальное
                        выделение формул, чтобы строить пригодный для поиска граф знаний по PDF-документам.
                    </p>
                </header>

                <div className="app-tabs">
                    <button
                        className={activeView === "analysis" ? "app-tab active" : "app-tab"}
                        onClick={() => setActiveView("analysis")}
                    >
                        Анализ PDF
                    </button>
                    <button
                        className={activeView === "graph" ? "app-tab active" : "app-tab"}
                        onClick={() => setActiveView("graph")}
                        disabled={!result}
                    >
                        Граф знаний
                    </button>
                </div>

                {activeView === "analysis" ? (
                    <>
                        <main className="layout">
                            <section className="panel controls">
                                <h2>Входные данные</h2>
                                <label className="upload-label">
                                    <span className="upload-title">PDF-документ</span>
                                    <input type="file" accept="application/pdf" onChange={handleFileChange} />
                                </label>
                                <div className="filename">{file ? file.name : "Файл не выбран"}</div>
                                <button className="analyze-button" onClick={handleSubmit} disabled={!file || loading}>
                                    {loading ? "Анализируем..." : "Анализировать"}
                                </button>
                                {error && <div className="error">{error}</div>}

                                {result && (
                                    <div className="grid-metrics">
                                        <article>
                                            <span>Абзацы</span>
                                            <strong>{result.metrics.total_paragraphs}</strong>
                                        </article>
                                        <article>
                                            <span>Средняя уверенность</span>
                                            <strong>{formatPercent(result.metrics.avg_confidence)}</strong>
                                        </article>
                                        <article>
                                            <span>Визуальные формулы</span>
                                            <strong>{result.metrics.visual_formulas_total ?? 0}</strong>
                                        </article>
                                        <article>
                                            <span>Время анализа</span>
                                            <strong>{formatSeconds(result.metrics.inference_time_sec)}</strong>
                                        </article>
                                    </div>
                                )}

                                <div className="model-box">
                                    <h3>Качество модели</h3>
                                    {trainingMetrics?.available ? (
                                        <>
                                            <p className="model-name">{trainingMetrics.model_name}</p>
                                            <div className="mini-metrics">
                                                <div>
                                                    <span>Accuracy на валидации</span>
                                                    <strong>{formatPercent((modelEval.eval_accuracy ?? 0) as number)}</strong>
                                                </div>
                                                <div>
                                                    <span>F1 macro</span>
                                                    <strong>{formatPercent((modelEval.eval_f1_macro ?? 0) as number)}</strong>
                                                </div>
                                                <div>
                                                    <span>Precision macro</span>
                                                    <strong>{formatPercent((modelEval.eval_precision_macro ?? 0) as number)}</strong>
                                                </div>
                                                <div>
                                                    <span>Recall macro</span>
                                                    <strong>{formatPercent((modelEval.eval_recall_macro ?? 0) as number)}</strong>
                                                </div>
                                                <div>
                                                    <span>Размер train/val</span>
                                                    <strong>
                                                        {trainingMetrics.train_size ?? 0}/{trainingMetrics.val_size ?? 0}
                                                    </strong>
                                                </div>
                                            </div>
                                        </>
                                    ) : (
                                        <p className="muted">{trainingMetrics?.message ?? "Метрики пока отсутствуют"}</p>
                                    )}
                                </div>

                                {comparisonTables && (
                                    <div className="project-box">
                                        <h3>Материалы для защиты</h3>
                                        <p>{comparisonTables.benchmark_note}</p>
                                        <div className="mini-metrics">
                                            <div>
                                                <span>Benchmark size</span>
                                                <strong>{comparisonTables.benchmark_size}</strong>
                                            </div>
                                            <div>
                                                <span>Выбранный подход</span>
                                                <strong>RoBERTa + rules</strong>
                                            </div>
                                        </div>
                                    </div>
                                )}
                            </section>

                            <section className="panel output">
                                <div className="tabs">
                                    {(Object.keys(LABEL_TITLE) as ContentTabKey[]).map((tab) => (
                                        <button
                                            key={tab}
                                            className={activeTab === tab ? "tab active" : "tab"}
                                            onClick={() => setActiveTab(tab)}
                                        >
                                            {LABEL_TITLE[tab]} ({tabCounters[tab]})
                                        </button>
                                    ))}
                                </div>

                                <div className="results">
                                    {activeTab === "theorems" && renderParagraphList(result?.theorems ?? [])}
                                    {activeTab === "proofs" && renderParagraphList(result?.proofs ?? [])}
                                    {activeTab === "formulas" && renderParagraphList(result?.formulas ?? [], true)}
                                    {activeTab === "other" && renderParagraphList(result?.other ?? [])}
                                    {activeTab === "entities" && renderEntityList()}
                                    {!result && <p className="muted">Загрузите PDF и запустите анализ.</p>}
                                </div>
                            </section>
                        </main>

                        <section className="reference-grid">
                            <BenchmarkTable
                                title="Почему текущее решение лучше альтернатив"
                                rows={comparisonTables?.method_comparison ?? []}
                                note={comparisonTables?.benchmark_note}
                            />
                            <BenchmarkTable
                                title="Почему выбрана RoBERTa"
                                rows={comparisonTables?.roberta_choice ?? []}
                                note="Сравнение показывает вклад самого transformer-backbone и вклад структурных правил поверх него."
                            />

                            <article className="panel reference-panel">
                                <div className="reference-head">
                                    <div>
                                        <h3>Как строится JSON</h3>
                                        <p>Ответ формируется как последовательная агрегация шагов пайплайна: PDF → классификация → сущности → visual formulas → metrics.</p>
                                    </div>
                                </div>
                                <ol className="reference-list ordered">
                                    {(projectReference?.json_building_steps ?? []).map((step) => (
                                        <li key={step}>{step}</li>
                                    ))}
                                </ol>
                                <pre className="json-block">
                                    {JSON.stringify(projectReference?.json_example ?? {}, null, 2)}
                                </pre>
                            </article>

                            <article className="panel reference-panel">
                                <div className="reference-head">
                                    <div>
                                        <h3>Пайплайн модели</h3>
                                        <p>Эти шаги можно использовать как устное объяснение архитектуры на защите.</p>
                                    </div>
                                </div>
                                <div className="step-list">
                                    {(projectReference?.pipeline_steps ?? []).map((step) => (
                                        <div key={step.title} className="step-card">
                                            <strong>{step.title}</strong>
                                            <p>{step.details}</p>
                                        </div>
                                    ))}
                                </div>
                            </article>

                            <article className="panel reference-panel">
                                <div className="reference-head">
                                    <div>
                                        <h3>Русский датасет</h3>
                                        <p>{projectReference?.dataset_support.summary}</p>
                                    </div>
                                </div>
                                <ul className="reference-list">
                                    {(projectReference?.dataset_support.files ?? []).map((filePath) => (
                                        <li key={filePath}>{filePath}</li>
                                    ))}
                                </ul>
                                <pre className="code-block">{projectReference?.dataset_support.retrain_command ?? ""}</pre>
                            </article>

                            <article className="panel reference-panel">
                                <div className="reference-head">
                                    <div>
                                        <h3>Поиск по графу</h3>
                                        <p>{projectReference?.graph_search.summary}</p>
                                    </div>
                                </div>
                                <ul className="reference-list">
                                    {(projectReference?.graph_search.steps ?? []).map((step) => (
                                        <li key={step}>{step}</li>
                                    ))}
                                </ul>
                            </article>
                        </section>
                    </>
                ) : (
                    <section className="panel graph-page">
                        <div className="graph-page-header">
                            <div>
                                <h2>Граф знаний</h2>
                                <p>
                                    Граф строится вертикально: документ наверху, затем классы узлов, затем сами
                                    теоремы, доказательства и формулы. Формулы отображаются как вырезанные PNG-фрагменты.
                                </p>
                            </div>
                            {result && (
                                <div className="graph-page-meta">
                                    <span>{result.metrics.filename ?? "PDF"}</span>
                                    <strong>{result.metrics.total_paragraphs} абзацев</strong>
                                </div>
                            )}
                        </div>
                        <KnowledgeGraph result={result} />
                    </section>
                )}
            </div>
        </div>
    );
}

export default App;
