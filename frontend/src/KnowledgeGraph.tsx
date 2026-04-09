import React, { useDeferredValue, useEffect, useMemo, useRef, useState } from "react";
import ReactFlow, {
    applyNodeChanges,
    Background,
    Controls,
    MarkerType,
    MiniMap,
    Position,
    type Edge,
    type Node,
    type NodeChange,
} from "reactflow";
import "reactflow/dist/style.css";

import type { AnalyzeResult, FormulaAsset, Paragraph } from "./api";

type KnowledgeGraphProps = {
    result: AnalyzeResult | null;
};

type GraphNodeData = {
    label?: React.ReactNode;
    title: string;
    subtitle: string;
    text: string;
    color: string;
    imageDataUri?: string;
    visualConfidence?: number;
};

const COLORS = {
    document: "#0f172a",
    theorem: "#0f766e",
    proof: "#8b5cf6",
    formula: "#2563eb",
} as const;

const ITEM_WIDTH = 230;
const FORMULA_WIDTH = 272;
const ITEM_GAP_Y = 132;
const TOP_ROW_Y = 28;
const CLASS_ROW_Y = 180;
const ITEM_START_Y = 340;
const COLUMN_X = {
    theorem: 80,
    proof: 390,
    formula: 700,
};

function shorten(text: string, maxLength: number): string {
    if (text.length <= maxLength) {
        return text;
    }
    return `${text.slice(0, maxLength - 1)}...`;
}

function GraphLabel({ data }: { data: GraphNodeData }) {
    return (
        <div className="kg-node">
            <span className="kg-node-kind" style={{ color: data.color }}>
                {data.subtitle}
            </span>
            <strong className="kg-node-title">{data.title}</strong>
            {data.imageDataUri ? (
                <img className="kg-node-image" src={data.imageDataUri} alt={data.title} />
            ) : (
                <span className="kg-node-text">{data.text}</span>
            )}
            {data.imageDataUri && (
                <span className="kg-node-text">
                    {data.text}
                    {typeof data.visualConfidence === "number" ? ` • ${(data.visualConfidence * 100).toFixed(1)}%` : ""}
                </span>
            )}
        </div>
    );
}

function makeNode(
    id: string,
    data: GraphNodeData,
    position: { x: number; y: number },
    matched = false,
    width = ITEM_WIDTH,
): Node<GraphNodeData> {
    return {
        id,
        position,
        draggable: true,
        sourcePosition: Position.Bottom,
        targetPosition: Position.Top,
        data: {
            ...data,
            title: data.title,
        },
        style: {
            width,
            borderRadius: 18,
            border: `2px solid ${matched ? data.color : `${data.color}33`}`,
            background: matched ? `${data.color}14` : "#ffffff",
            boxShadow: matched ? `0 0 0 4px ${data.color}1a` : "0 14px 30px rgba(15, 31, 26, 0.10)",
            padding: 0,
        },
    };
}

function makeEdge(id: string, source: string, target: string, label: string, color: string): Edge {
    return {
        id,
        source,
        target,
        label,
        markerEnd: {
            type: MarkerType.ArrowClosed,
            color,
        },
        style: {
            stroke: color,
            strokeWidth: 1.6,
        },
        labelStyle: {
            fill: "#42534c",
            fontSize: 11,
        },
    };
}

function assetForFormula(item: Paragraph): FormulaAsset | null {
    return item.formula_asset ?? null;
}

function buildGraph(
    result: AnalyzeResult,
    searchQuery: string,
    savedPositions: Record<string, { x: number; y: number }>,
) {
    const nodes: Node<GraphNodeData>[] = [];
    const edges: Edge[] = [];
    const search = searchQuery.trim().toLowerCase();

    const documentId = "document";
    nodes.push(
        makeNode(
            documentId,
            {
                title: result.metrics.filename ?? "Документ",
                subtitle: "PDF",
                text: `${result.metrics.total_paragraphs} абзацев • ${result.metrics.visual_formulas_total ?? 0} визуальных формул`,
                color: COLORS.document,
            },
            savedPositions[documentId] ?? { x: 390, y: TOP_ROW_Y },
            search.length > 0 && (result.metrics.filename ?? "").toLowerCase().includes(search),
            280,
        ),
    );

    const classes = [
        { id: "class-theorem", title: "Теоремы", key: "THEOREM", color: COLORS.theorem, x: COLUMN_X.theorem },
        { id: "class-proof", title: "Доказательства", key: "PROOF", color: COLORS.proof, x: COLUMN_X.proof },
        { id: "class-formula", title: "Формулы", key: "FORMULA", color: COLORS.formula, x: COLUMN_X.formula },
    ] as const;

    classes.forEach((item) => {
        nodes.push(
            makeNode(
                item.id,
                {
                    title: item.title,
                    subtitle: "Класс",
                    text: item.key,
                    color: item.color,
                },
                savedPositions[item.id] ?? { x: item.x, y: CLASS_ROW_Y },
            ),
        );
        edges.push(makeEdge(`edge-${documentId}-${item.id}`, documentId, item.id, "содержит", item.color));
    });

    const pageIndex = new Map<number, string[]>();
    const theoremIdsByPage = new Map<number, string[]>();

    const groups: Array<{
        items: Paragraph[];
        prefix: string;
        classId: string;
        color: string;
        typeLabel: string;
        x: number;
    }> = [
        { items: result.theorems, prefix: "theorem", classId: "class-theorem", color: COLORS.theorem, typeLabel: "Теорема", x: COLUMN_X.theorem },
        { items: result.proofs, prefix: "proof", classId: "class-proof", color: COLORS.proof, typeLabel: "Доказательство", x: COLUMN_X.proof },
        { items: result.formulas, prefix: "formula", classId: "class-formula", color: COLORS.formula, typeLabel: "Формула", x: COLUMN_X.formula },
    ];

    groups.forEach((group) => {
        group.items.forEach((item, index) => {
            const nodeId = `${group.prefix}-${index}`;
            const formulaAsset = group.prefix === "formula" ? assetForFormula(item) : null;
            const haystack = `${item.text} ${item.page} ${group.typeLabel}`.toLowerCase();
            const matched = search.length > 0 && haystack.includes(search);

            nodes.push(
                makeNode(
                    nodeId,
                    {
                        title: formulaAsset ? `Формула • стр. ${item.page}` : shorten(item.text, 54),
                        subtitle: `Страница ${item.page}`,
                        text: formulaAsset ? shorten(formulaAsset.text || item.text, 82) : `${group.typeLabel} • ${(item.confidence * 100).toFixed(1)}%`,
                        color: group.color,
                        imageDataUri: formulaAsset?.image_data_uri,
                        visualConfidence: formulaAsset?.visual_confidence,
                    },
                    savedPositions[nodeId] ?? { x: group.x, y: ITEM_START_Y + index * ITEM_GAP_Y },
                    matched,
                    formulaAsset ? FORMULA_WIDTH : ITEM_WIDTH,
                ),
            );
            edges.push(makeEdge(`edge-${group.classId}-${nodeId}`, group.classId, nodeId, "экземпляр", group.color));

            pageIndex.set(item.page, [...(pageIndex.get(item.page) ?? []), nodeId]);
            if (group.prefix === "theorem") {
                theoremIdsByPage.set(item.page, [...(theoremIdsByPage.get(item.page) ?? []), nodeId]);
            }
        });
    });

    result.proofs.forEach((proof, index) => {
        const proofId = `proof-${index}`;
        const theoremCandidates = [
            ...(theoremIdsByPage.get(proof.page) ?? []),
            ...(theoremIdsByPage.get(proof.page - 1) ?? []),
            ...(theoremIdsByPage.get(proof.page + 1) ?? []),
        ];
        if (theoremCandidates[0]) {
            edges.push(makeEdge(`edge-${proofId}-${theoremCandidates[0]}`, theoremCandidates[0], proofId, "доказывается", COLORS.proof));
        }
    });

    result.formulas.forEach((formula, index) => {
        const formulaId = `formula-${index}`;
        const siblings = pageIndex.get(formula.page) ?? [];
        siblings
            .filter((itemId) => itemId.startsWith("theorem-") || itemId.startsWith("proof-"))
            .slice(0, 2)
            .forEach((targetId, siblingIndex) => {
                edges.push(makeEdge(`edge-${targetId}-${formulaId}-${siblingIndex}`, targetId, formulaId, "использует", COLORS.formula));
            });
    });

    if (!search) {
        return { nodes, edges };
    }

    const matchedIds = new Set(
        nodes
            .filter((node) => {
                const searchable = `${node.data.title} ${node.data.text} ${node.data.subtitle}`.toLowerCase();
                return searchable.includes(search);
            })
            .map((node) => node.id),
    );

    matchedIds.add(documentId);
    edges.forEach((edge) => {
        if (matchedIds.has(edge.source) || matchedIds.has(edge.target)) {
            matchedIds.add(edge.source);
            matchedIds.add(edge.target);
        }
    });

    return {
        nodes: nodes.filter((node) => matchedIds.has(node.id)),
        edges: edges.filter((edge) => matchedIds.has(edge.source) && matchedIds.has(edge.target)),
    };
}

export default function KnowledgeGraph({ result }: KnowledgeGraphProps) {
    const [search, setSearch] = useState("");
    const [nodes, setNodes] = useState<Node<GraphNodeData>[]>([]);
    const [edges, setEdges] = useState<Edge[]>([]);
    const deferredSearch = useDeferredValue(search);
    const positionsRef = useRef<Record<string, { x: number; y: number }>>({});

    const graph = useMemo(() => {
        if (!result) {
            return { nodes: [], edges: [] };
        }
        return buildGraph(result, deferredSearch, positionsRef.current);
    }, [deferredSearch, result]);

    useEffect(() => {
        setNodes(graph.nodes);
        setEdges(graph.edges);
    }, [graph]);

    if (!result) {
        return <p className="muted">Сначала загрузите PDF и выполните анализ.</p>;
    }

    const handleNodesChange = (changes: NodeChange[]) => {
        setNodes((current) => {
            const next = applyNodeChanges(changes, current);
            next.forEach((node) => {
                positionsRef.current[node.id] = node.position;
            });
            return next;
        });
    };

    const visibleTheorems = nodes.filter((node) => node.id.startsWith("theorem-")).length;
    const visibleProofs = nodes.filter((node) => node.id.startsWith("proof-")).length;
    const visibleFormulas = nodes.filter((node) => node.id.startsWith("formula-")).length;

    return (
        <div className="knowledge-graph">
            <aside className="knowledge-sidebar">
                <div className="knowledge-search">
                    <label htmlFor="graph-search">Поиск по графу</label>
                    <input
                        id="graph-search"
                        type="text"
                        value={search}
                        onChange={(event) => setSearch(event.target.value)}
                        placeholder="Теорема, страница, формула..."
                    />
                    <p className="knowledge-hint">
                        Фильтрация идёт по заголовку узла, тексту, типу и номеру страницы. Для контекста сохраняются соседние связи.
                    </p>
                </div>

                <div className="knowledge-summary">
                    <article>
                        <span>Узлы</span>
                        <strong>{nodes.length}</strong>
                    </article>
                    <article>
                        <span>Связи</span>
                        <strong>{edges.length}</strong>
                    </article>
                    <article>
                        <span>Теоремы</span>
                        <strong>{visibleTheorems}</strong>
                    </article>
                    <article>
                        <span>Доказательства</span>
                        <strong>{visibleProofs}</strong>
                    </article>
                    <article>
                        <span>Формулы</span>
                        <strong>{visibleFormulas}</strong>
                    </article>
                </div>

                <div className="knowledge-legend">
                    <h3>Легенда</h3>
                    {[
                        ["Теоремы", COLORS.theorem],
                        ["Доказательства", COLORS.proof],
                        ["Формулы", COLORS.formula],
                    ].map(([label, color]) => (
                        <div key={label} className="knowledge-legend-item">
                            <span className="knowledge-legend-color" style={{ backgroundColor: color }} />
                            <span>{label}</span>
                        </div>
                    ))}
                </div>

                <div className="knowledge-legend">
                    <h3>Навигация</h3>
                    <p className="knowledge-hint">Граф изначально строится сверху вниз. Любой узел можно перетаскивать мышью, чтобы вручную разложить локальные связи.</p>
                </div>
            </aside>

            <div className="knowledge-canvas">
                <ReactFlow
                    nodes={nodes.map((node) => ({
                        ...node,
                        data: {
                            ...node.data,
                            label: <GraphLabel data={node.data} />,
                        },
                    }))}
                    edges={edges}
                    onNodesChange={handleNodesChange}
                    fitView
                    fitViewOptions={{ padding: 0.12 }}
                    nodesDraggable
                    nodesConnectable={false}
                    elementsSelectable
                    proOptions={{ hideAttribution: true }}
                >
                    <MiniMap pannable zoomable />
                    <Controls showInteractive={false} />
                    <Background color="#d8e1dd" gap={22} />
                </ReactFlow>
            </div>
        </div>
    );
}
