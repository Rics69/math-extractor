import axios from "axios";

const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

export interface Paragraph {
    page: number;
    text: string;
    label: string;
    model_label?: string;
    confidence: number;
    entities: { text: string; label: string }[];
    rule_applied?: string | null;
    formula_asset?: FormulaAsset | null;
}

export interface AnalyzeMetrics {
    model: string;
    device: string;
    total_paragraphs: number;
    avg_confidence: number;
    label_distribution: Record<string, number>;
    avg_confidence_by_label: Record<string, number>;
    rule_overrides: number;
    entities_total: number;
    visual_formulas_total?: number;
    inference_time_sec?: number;
    filename?: string;
}

export interface TrainingMetrics {
    available: boolean;
    message?: string;
    model_name?: string;
    max_length?: number;
    train_size?: number;
    val_size?: number;
    labels?: Record<string, number>;
    eval?: Record<string, number>;
}

export interface AnalyzeResult {
    theorems: Paragraph[];
    proofs: Paragraph[];
    formulas: Paragraph[];
    other: Paragraph[];
    metrics: AnalyzeMetrics;
    visual_formulas: VisualFormula[];
    entities: {
        page: number;
        context: string;
        entity: string;
        entity_label: string;
        confidence: number;
    }[];
}

export interface FormulaBBox {
    x0: number;
    y0: number;
    x1: number;
    y1: number;
    width: number;
    height: number;
}

export interface FormulaAsset {
    id: string;
    page: number;
    text: string;
    visual_confidence: number;
    image_data_uri: string;
    image_width?: number;
    image_height?: number;
    bbox: FormulaBBox;
}

export interface VisualFormula extends FormulaAsset {}

export interface ComparisonRow {
    method: string;
    precision_macro: number;
    recall_macro: number;
    macro_f1: number;
    accuracy: number;
    document_time_sec: number;
    source: string;
    selected: boolean;
    rationale: string;
}

export interface ProjectReference {
    tables: {
        generated_at: string | null;
        benchmark_note: string;
        benchmark_size: number;
        benchmark_labels: Record<string, number>;
        method_comparison: ComparisonRow[];
        roberta_choice: ComparisonRow[];
    };
    pipeline_steps: { title: string; details: string }[];
    json_building_steps: string[];
    json_example: Record<string, unknown>;
    graph_search: {
        summary: string;
        steps: string[];
    };
    dataset_support: {
        summary: string;
        files: string[];
        retrain_command: string;
    };
}

export async function analyzePdf(file: File): Promise<AnalyzeResult> {
    const formData = new FormData();
    formData.append("file", file);

    const res = await axios.post<AnalyzeResult>(
        `${API_URL}/api/analyze-pdf`,
        formData,
        {
            headers: { "Content-Type": "multipart/form-data" },
        }
    );

    return res.data;
}

export async function fetchModelMetrics(): Promise<TrainingMetrics> {
    const res = await axios.get<TrainingMetrics>(`${API_URL}/api/model-metrics`);
    return res.data;
}

export async function fetchProjectReference(): Promise<ProjectReference> {
    const res = await axios.get<ProjectReference>(`${API_URL}/api/project-reference`);
    return res.data;
}
