import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ExternalLink,
  Layers,
  Pin,
  RotateCcw,
  Route,
  Star,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { api } from '../api';
import type {
  GlobalGraphNode,
  GlobalGraphResponse,
  GraphPathResponse,
  Modality,
  TagCount,
  TopicCluster,
} from '../types';

const MODALITY_LABELS: Record<Modality, string> = {
  code: '代码',
  markdown: '笔记',
  pdf: 'PDF',
  office: '课件/文档',
  image: '截图',
};

const RELATION_LABELS: Record<string, string> = {
  user_pin: '手动固定',
  md_link: '笔记互链',
  mentions_file: '提到了该文件',
  shared_symbol: '包含相同代码/函数',
  error_match: '相同报错',
  co_session_semantic: '同一时段整理',
  semantic_neighbor: '主题高度相关',
};

const CLUSTER_COLORS = [
  '#38bdf8',
  '#34d399',
  '#a78bfa',
  '#fb923c',
  '#f472b6',
  '#facc15',
  '#60a5fa',
  '#2dd4bf',
];

interface GlobalGraphViewProps {
  tags: TagCount[];
  onOpenDocumentInSearch: (docId: number) => void;
}

interface PositionedNode extends GlobalGraphNode {
  x: number;
  y: number;
}

function computeStableLayout(
  nodes: GlobalGraphNode[],
  edges: { src: number; dst: number; weight: number }[]
): PositionedNode[] {
  const w = 1040;
  const h = 640;
  const cx = w / 2;
  const cy = h / 2;
  if (nodes.length === 0) return [];

  const sorted = [...nodes].sort((a, b) => b.degree - a.degree || a.id - b.id);
  const pos = new Map<number, { x: number; y: number }>();
  sorted.forEach((n, idx) => {
    const ring = idx < 4 ? 0 : idx < 14 ? 1 : 2;
    const radius = ring === 0 ? (sorted.length === 1 ? 0 : 120) : ring === 1 ? 245 : 340;
    const angle = (idx / Math.max(1, sorted.length)) * Math.PI * 2 - Math.PI / 2;
    pos.set(n.id, {
      x: cx + Math.cos(angle) * radius * 1.18,
      y: cy + Math.sin(angle) * radius * 0.84,
    });
  });

  const k = Math.sqrt((w * h) / Math.max(2, nodes.length)) * 0.88;
  for (let iter = 0; iter < 55; iter++) {
    const disp = new Map<number, { dx: number; dy: number }>();
    for (const n of nodes) disp.set(n.id, { dx: 0, dy: 0 });

    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const a = nodes[i].id;
        const b = nodes[j].id;
        const pa = pos.get(a)!;
        const pb = pos.get(b)!;
        let vx = pa.x - pb.x;
        let vy = pa.y - pb.y;
        const dist = Math.hypot(vx, vy) || 0.01;
        const force = (k * k) / dist;
        vx = (vx / dist) * force;
        vy = (vy / dist) * force;
        disp.get(a)!.dx += vx;
        disp.get(a)!.dy += vy;
        disp.get(b)!.dx -= vx;
        disp.get(b)!.dy -= vy;
      }
    }

    for (const e of edges) {
      const pa = pos.get(e.src);
      const pb = pos.get(e.dst);
      if (!pa || !pb) continue;
      let vx = pa.x - pb.x;
      let vy = pa.y - pb.y;
      const dist = Math.hypot(vx, vy) || 0.01;
      const force = ((dist * dist) / k) * (0.4 + e.weight * 0.4);
      vx = (vx / dist) * force;
      vy = (vy / dist) * force;
      disp.get(e.src)!.dx -= vx;
      disp.get(e.src)!.dy -= vy;
      disp.get(e.dst)!.dx += vx;
      disp.get(e.dst)!.dy += vy;
    }

    const temp = 30 * (1 - iter / 58);
    for (const n of nodes) {
      const p = pos.get(n.id)!;
      const d = disp.get(n.id)!;
      d.dx += (cx - p.x) * 0.035;
      d.dy += (cy - p.y) * 0.035;
      const mag = Math.hypot(d.dx, d.dy) || 0.01;
      p.x = Math.min(w - 95, Math.max(95, p.x + (d.dx / mag) * Math.min(mag, temp)));
      p.y = Math.min(h - 65, Math.max(65, p.y + (d.dy / mag) * Math.min(mag, temp)));
    }
  }

  return nodes.map((n) => ({
    ...n,
    x: pos.get(n.id)?.x ?? cx,
    y: pos.get(n.id)?.y ?? cy,
  }));
}

export const GlobalGraphView: React.FC<GlobalGraphViewProps> = ({
  tags,
  onOpenDocumentInSearch,
}) => {
  const [data, setData] = useState<GlobalGraphResponse | null>(null);
  const [clusters, setClusters] = useState<TopicCluster[]>([]);
  const [colorBy, setColorBy] = useState<'modality' | 'cluster'>('cluster');
  const [loading, setLoading] = useState(true);
  const [modality, setModality] = useState<Modality | 'all'>('all');
  const [selectedTag, setSelectedTag] = useState<string>('');
  const [starredOnly, setStarredOnly] = useState(false);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [hoveredId, setHoveredId] = useState<number | null>(null);

  // Shortest Path Finder state
  const [pathMode, setPathMode] = useState(false);
  const [pathSrcId, setPathSrcId] = useState<number | null>(null);
  const [pathDstId, setPathDstId] = useState<number | null>(null);
  const [pathResult, setPathResult] = useState<GraphPathResponse | null>(null);
  const [pathLoading, setPathLoading] = useState(false);

  // Pan, Zoom & Live Node Drag state
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [nodeOffsets, setNodeOffsets] = useState<Record<number, { x: number; y: number }>>({});
  const panDragRef = useRef<{ x: number; y: number; px: number; py: number } | null>(null);
  const nodeDragRef = useRef<{
    id: number;
    startClientX: number;
    startClientY: number;
    origX: number;
    origY: number;
    moved: boolean;
  } | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const loadGraph = useCallback(async () => {
    setLoading(true);
    try {
      const [res, clusterRes] = await Promise.all([
        api.getGlobalGraph({
          modality: modality === 'all' ? null : modality,
          tag: selectedTag || null,
          starred_only: starredOnly,
          min_weight: 0.55,
        }),
        api.getClusters().catch(() => ({ k: 0, clusters: [], total_docs: 0 })),
      ]);
      setData(res);
      setClusters(clusterRes.clusters);
      setNodeOffsets({});
      if (res.nodes.length > 0 && !res.nodes.some((n) => n.id === selectedId)) {
        setSelectedId(res.nodes[0].id);
      }
    } finally {
      setLoading(false);
    }
  }, [modality, selectedTag, starredOnly, selectedId]);

  useEffect(() => {
    void loadGraph();
  }, [loadGraph]);

  const docClusterMap = useMemo(() => {
    const m = new Map<number, TopicCluster>();
    for (const c of clusters) {
      for (const did of c.doc_ids) m.set(did, c);
    }
    return m;
  }, [clusters]);

  const basePositioned = useMemo(
    () => (data ? computeStableLayout(data.nodes, data.edges) : []),
    [data]
  );

  const positioned = useMemo(
    () =>
      basePositioned.map((n) => {
        const custom = nodeOffsets[n.id];
        return custom ? { ...n, x: custom.x, y: custom.y } : n;
      }),
    [basePositioned, nodeOffsets]
  );

  const nodeMap = useMemo(() => {
    const m = new Map<number, PositionedNode>();
    for (const n of positioned) m.set(n.id, n);
    return m;
  }, [positioned]);

  // Run shortest path query whenever both src & dst are selected
  useEffect(() => {
    if (!pathMode || pathSrcId == null || pathDstId == null) {
      setPathResult(null);
      return;
    }
    setPathLoading(true);
    api
      .findGraphPath(pathSrcId, pathDstId, 5)
      .then((res) => setPathResult(res))
      .catch(() => setPathResult(null))
      .finally(() => setPathLoading(false));
  }, [pathMode, pathSrcId, pathDstId]);

  const pathNodeIds = useMemo(() => {
    const s = new Set<number>();
    if (pathResult?.found) {
      for (const n of pathResult.nodes) s.add(n.id);
    }
    return s;
  }, [pathResult]);

  const pathEdgeKeys = useMemo(() => {
    const s = new Set<string>();
    if (pathResult?.found) {
      for (const e of pathResult.edges) {
        const a = Math.min(e.src, e.dst);
        const b = Math.max(e.src, e.dst);
        s.add(`${a}-${b}`);
      }
    }
    return s;
  }, [pathResult]);

  const focusId = hoveredId ?? selectedId;
  const connectedIds = useMemo(() => {
    const set = new Set<number>();
    if (!focusId || !data) return set;
    set.add(focusId);
    for (const e of data.edges) {
      if (e.src === focusId) set.add(e.dst);
      if (e.dst === focusId) set.add(e.src);
    }
    return set;
  }, [focusId, data]);

  const selectedNode = selectedId != null ? nodeMap.get(selectedId) ?? null : null;
  const selectedEdges = useMemo(() => {
    if (!selectedNode || !data) return [];
    return data.edges
      .filter((e) => e.src === selectedNode.id || e.dst === selectedNode.id)
      .sort((a, b) => b.weight - a.weight);
  }, [selectedNode, data]);

  const handleNodeClick = (id: number) => {
    if (nodeDragRef.current?.moved) return;
    setSelectedId(id);
    if (pathMode) {
      if (pathSrcId == null || (pathSrcId != null && pathDstId != null)) {
        setPathSrcId(id);
        setPathDstId(null);
        setPathResult(null);
      } else if (id !== pathSrcId) {
        setPathDstId(id);
      }
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (nodeDragRef.current && svgRef.current) {
      const rect = svgRef.current.getBoundingClientRect();
      const scaleX = 1040 / Math.max(1, rect.width) / zoom;
      const scaleY = 640 / Math.max(1, rect.height) / zoom;
      const dx = (e.clientX - nodeDragRef.current.startClientX) * scaleX;
      const dy = (e.clientY - nodeDragRef.current.startClientY) * scaleY;
      if (Math.hypot(dx, dy) > 3) {
        nodeDragRef.current.moved = true;
      }
      const { id, origX, origY } = nodeDragRef.current;
      setNodeOffsets((prev) => ({
        ...prev,
        [id]: { x: origX + dx, y: origY + dy },
      }));
      return;
    }
    if (panDragRef.current) {
      setPan({
        x: panDragRef.current.px + (e.clientX - panDragRef.current.x),
        y: panDragRef.current.py + (e.clientY - panDragRef.current.y),
      });
    }
  };

  const handlePointerUp = () => {
    panDragRef.current = null;
    window.setTimeout(() => {
      nodeDragRef.current = null;
    }, 0);
  };

  return (
    <div className="global-graph-shell">
      <div className="global-graph-toolbar">
        <div className="toolbar-group">
          <div className="scope-bar" role="group" aria-label="图谱文件类型筛选">
            {(['all', 'code', 'markdown', 'pdf', 'office', 'image'] as const).map((m) => (
              <button
                key={m}
                type="button"
                className={`filter-chip${modality === m ? ' active' : ''}`}
                onClick={() => setModality(m)}
              >
                {m !== 'all' && <span className={`mod-dot mod-${m}`} />}
                <span>{m === 'all' ? '全部' : MODALITY_LABELS[m]}</span>
              </button>
            ))}
          </div>

          <button
            type="button"
            className={`filter-chip star-filter-chip${starredOnly ? ' active' : ''}`}
            aria-pressed={starredOnly}
            onClick={() => setStarredOnly((v) => !v)}
          >
            <Star size={12} fill={starredOnly ? 'currentColor' : 'none'} />
            <span>仅看收藏</span>
          </button>

          {tags.length > 0 && (
            <select
              className="graph-tag-select"
              aria-label="按标签筛选图谱"
              value={selectedTag}
              onChange={(e) => setSelectedTag(e.target.value)}
            >
              <option value="">全部标签</option>
              {tags.map((t) => (
                <option key={t.tag} value={t.tag}>
                  #{t.tag} ({t.count})
                </option>
              ))}
            </select>
          )}

          <button
            type="button"
            className={`filter-chip${colorBy === 'cluster' ? ' active' : ''}`}
            onClick={() => setColorBy((c) => (c === 'cluster' ? 'modality' : 'cluster'))}
            title="切换节点着色方式：语义主题星团 / 文件类型"
          >
            <Layers size={12} />
            <span>{colorBy === 'cluster' ? '主题星团着色' : '文件类型着色'}</span>
          </button>

          <button
            type="button"
            className={`filter-chip path-mode-chip${pathMode ? ' active' : ''}`}
            onClick={() => {
              const next = !pathMode;
              setPathMode(next);
              if (!next) {
                setPathSrcId(null);
                setPathDstId(null);
                setPathResult(null);
              } else if (selectedId != null) {
                setPathSrcId(selectedId);
                setPathDstId(null);
              }
            }}
          >
            <Route size={12} />
            <span>找关联路径</span>
          </button>
        </div>

        <div className="toolbar-group">
          {data && (
            <span className="graph-stats-text">
              {data.stats.node_count} 份资料 · {data.stats.edge_count} 条关联
            </span>
          )}
          <button
            type="button"
            className="icon-btn"
            aria-label="缩小图谱"
            onClick={() => setZoom((z) => Math.max(0.55, +(z - 0.15).toFixed(2)))}
          >
            <ZoomOut size={15} />
          </button>
          <span className="zoom-label">{Math.round(zoom * 100)}%</span>
          <button
            type="button"
            className="icon-btn"
            aria-label="放大图谱"
            onClick={() => setZoom((z) => Math.min(2.2, +(z + 0.15).toFixed(2)))}
          >
            <ZoomIn size={15} />
          </button>
          <button
            type="button"
            className="icon-btn"
            title="重置视角与节点位置"
            aria-label="重置视角与节点位置"
            onClick={() => {
              setZoom(1);
              setPan({ x: 0, y: 0 });
              setNodeOffsets({});
            }}
          >
            <RotateCcw size={14} />
          </button>
        </div>
      </div>

      {pathMode && (
        <div className="graph-path-bar" role="region" aria-label="最短路径查找栏">
          <Route size={14} />
          <span>起点：</span>
          <select
            aria-label="路径起点"
            value={pathSrcId ?? ''}
            onChange={(e) => setPathSrcId(e.target.value ? Number(e.target.value) : null)}
          >
            <option value="">点击节点或选择起点…</option>
            {data?.nodes.map((n) => (
              <option key={n.id} value={n.id}>
                {n.file_name}
              </option>
            ))}
          </select>
          <span>→ 终点：</span>
          <select
            aria-label="路径终点"
            value={pathDstId ?? ''}
            onChange={(e) => setPathDstId(e.target.value ? Number(e.target.value) : null)}
          >
            <option value="">点击节点或选择终点…</option>
            {data?.nodes.map((n) => (
              <option key={n.id} value={n.id}>
                {n.file_name}
              </option>
            ))}
          </select>
          {pathLoading && <span className="muted-copy">正在计算最短路径…</span>}
          {pathResult && (
            <span className={`path-status-pill${pathResult.found ? ' is-found' : ''}`}>
              {pathResult.found
                ? `已连通（${pathResult.hops} 跳）`
                : '两份资料当前无连通路径'}
            </span>
          )}
          <button
            type="button"
            className="icon-btn"
            aria-label="关闭路径模式"
            onClick={() => {
              setPathMode(false);
              setPathSrcId(null);
              setPathDstId(null);
              setPathResult(null);
            }}
          >
            <X size={14} />
          </button>
        </div>
      )}

      <div className="global-graph-body">
        <div
          className="global-graph-stage"
          onWheel={(e) => {
            e.preventDefault();
            const delta = e.deltaY < 0 ? 0.1 : -0.1;
            setZoom((z) => Math.min(2.2, Math.max(0.55, +(z + delta).toFixed(2))));
          }}
          onPointerDown={(e) => {
            if ((e.target as HTMLElement).closest('.g-node')) return;
            panDragRef.current = { x: e.clientX, y: e.clientY, px: pan.x, py: pan.y };
          }}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
        >
          {colorBy === 'cluster' && clusters.length > 0 && (
            <div className="graph-cluster-legend" aria-label="语义主题星团图例">
              {clusters.map((c) => (
                <span key={c.id} className="legend-pill">
                  <span
                    className="cluster-dot"
                    style={{ background: CLUSTER_COLORS[c.color_index % CLUSTER_COLORS.length] }}
                  />
                  <span>{c.label}</span>
                </span>
              ))}
            </div>
          )}

          {loading && !data ? (
            <div className="graph-loading">正在构建本地知识图谱…</div>
          ) : positioned.length === 0 ? (
            <div className="graph-loading">当前筛选条件下暂无资料节点</div>
          ) : (
            <svg ref={svgRef} className="global-graph-svg" viewBox="0 0 1040 640">
              <g transform={`translate(${pan.x} ${pan.y}) scale(${zoom})`}>
                {data?.edges.map((e, idx) => {
                  const a = nodeMap.get(e.src);
                  const b = nodeMap.get(e.dst);
                  if (!a || !b) return null;
                  const edgeKey = `${Math.min(e.src, e.dst)}-${Math.max(e.src, e.dst)}`;
                  const inPath = pathEdgeKeys.has(edgeKey);
                  const isHot = inPath || (!pathResult?.found && (focusId === e.src || focusId === e.dst));
                  const isDim = pathResult?.found
                    ? !inPath
                    : focusId != null && !isHot;
                  return (
                    <line
                      key={`${e.src}-${e.dst}-${idx}`}
                      x1={a.x}
                      y1={a.y}
                      x2={b.x}
                      y2={b.y}
                      className={`g-edge${e.manual ? ' is-manual' : ''}${inPath ? ' is-path' : ''}${isHot ? ' is-hot' : ''}${isDim ? ' is-dim' : ''}`}
                      strokeWidth={inPath ? 3.8 : e.manual ? 2.6 : isHot ? 2.2 : 1.25}
                      strokeDasharray={e.manual && !inPath ? '5 3' : undefined}
                    />
                  );
                })}

                {positioned.map((n) => {
                  const isSel = n.id === selectedId || n.id === pathSrcId || n.id === pathDstId;
                  const inPath = pathNodeIds.has(n.id);
                  const isDim = pathResult?.found
                    ? !inPath
                    : focusId != null && !connectedIds.has(n.id);
                  const r = Math.min(20, 11 + n.degree * 1.05);
                  const cluster = docClusterMap.get(n.id);
                  const clusterFill =
                    colorBy === 'cluster' && cluster
                      ? CLUSTER_COLORS[cluster.color_index % CLUSTER_COLORS.length]
                      : undefined;
                  return (
                    <g
                      key={n.id}
                      className={`g-node${isSel ? ' is-selected' : ''}${inPath ? ' is-path' : ''}${isDim ? ' is-dim' : ''}`}
                      onPointerDown={(e) => {
                        e.stopPropagation();
                        nodeDragRef.current = {
                          id: n.id,
                          startClientX: e.clientX,
                          startClientY: e.clientY,
                          origX: n.x,
                          origY: n.y,
                          moved: false,
                        };
                      }}
                      onClick={() => handleNodeClick(n.id)}
                      onDoubleClick={() => onOpenDocumentInSearch(n.id)}
                      onMouseEnter={() => setHoveredId(n.id)}
                      onMouseLeave={() => setHoveredId(null)}
                    >
                      <circle
                        cx={n.x}
                        cy={n.y}
                        r={r + 5}
                        className={`graph-node-halo mod-${n.modality}`}
                        style={clusterFill ? { fill: clusterFill, opacity: 0.22 } : undefined}
                      />
                      <circle
                        cx={n.x}
                        cy={n.y}
                        r={r}
                        className={`graph-node mod-${n.modality}`}
                        style={clusterFill ? { fill: clusterFill } : undefined}
                      />
                      {n.starred && (
                        <text x={n.x} y={n.y + 4} textAnchor="middle" className="g-star-glyph">
                          ★
                        </text>
                      )}
                      <text x={n.x} y={n.y + r + 15} textAnchor="middle" className="g-node-label">
                        {n.file_name.length > 22 ? `${n.file_name.slice(0, 19)}…` : n.file_name}
                      </text>
                    </g>
                  );
                })}
              </g>
            </svg>
          )}
          <div className="graph-drag-hint">拖拽任意节点可自由排版 · 滚轮缩放 · 双击节点直达预览</div>
        </div>

        <aside className="global-graph-side" aria-label="节点与路径详情">
          {pathResult?.found && (
            <div className="g-path-card">
              <div className="g-side-edges-title">
                最短关联路径（{pathResult.hops} 跳）
              </div>
              <ol className="g-path-steps">
                {pathResult.edges.map((e, idx) => {
                  const srcNode = pathResult.nodes[idx];
                  const dstNode = pathResult.nodes[idx + 1];
                  return (
                    <li key={idx} className="g-path-step">
                      <div className="g-path-nodes">
                        <strong>{srcNode?.file_name}</strong> → <strong>{dstNode?.file_name}</strong>
                      </div>
                      <div className="g-path-ev">
                        {RELATION_LABELS[e.relation] ?? e.relation}：{e.evidence}
                      </div>
                    </li>
                  );
                })}
              </ol>
            </div>
          )}

          {selectedNode ? (
            <>
              <div className="g-side-head">
                <div className="g-side-title-row">
                  <span className={`mod-dot mod-${selectedNode.modality}`} />
                  <h3>{selectedNode.title || selectedNode.file_name}</h3>
                </div>
                <div className="g-side-path">{selectedNode.rel_path}</div>
                {docClusterMap.get(selectedNode.id) && (
                  <div className="g-cluster-tag">
                    主题星团：{docClusterMap.get(selectedNode.id)!.label}
                  </div>
                )}
                {selectedNode.tags.length > 0 && (
                  <div className="tag-list-inline">
                    {selectedNode.tags.map((t) => (
                      <span key={t} className="tag-pill">
                        #{t}
                      </span>
                    ))}
                  </div>
                )}
                <button
                  type="button"
                  className="btn-primary g-open-btn"
                  onClick={() => onOpenDocumentInSearch(selectedNode.id)}
                >
                  <ExternalLink size={14} />
                  <span>打开预览详情</span>
                </button>
              </div>

              <div className="g-side-edges-title">关联资料（{selectedEdges.length}）</div>
              <ul className="g-side-edges">
                {selectedEdges.map((e, i) => {
                  const peerId = e.src === selectedNode.id ? e.dst : e.src;
                  const peer = nodeMap.get(peerId);
                  if (!peer) return null;
                  return (
                    <li key={`${peerId}-${i}`}>
                      <button
                        type="button"
                        className="graph-card-btn"
                        onClick={() => setSelectedId(peerId)}
                      >
                        <div className="graph-card-top">
                          <span className={`mod-dot mod-${peer.modality}`} />
                          <span className="graph-card-name">{peer.file_name}</span>
                        </div>
                        <div className="graph-card-badges">
                          <span className={`graph-rel-tag${e.manual ? ' is-manual' : ''}`}>
                            {e.manual && <Pin size={10} />}
                            {RELATION_LABELS[e.relation] ?? e.relation}
                          </span>
                          <span className="graph-mod-tag">{MODALITY_LABELS[peer.modality]}</span>
                        </div>
                        <div className="graph-card-evidence">{e.evidence}</div>
                      </button>
                    </li>
                  );
                })}
              </ul>
            </>
          ) : (
            <p className="graph-empty">点击左侧画布中的任意节点查看详细信息。</p>
          )}
        </aside>
      </div>
    </div>
  );
};
