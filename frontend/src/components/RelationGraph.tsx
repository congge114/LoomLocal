import React, { useEffect, useState } from 'react';
import { ChevronDown, ChevronUp, GitFork, Link2, Pin, X } from 'lucide-react';
import { api } from '../api';
import type { DocumentListItem, GraphResponse, Modality } from '../types';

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

interface RelationGraphProps {
  graph: GraphResponse | null;
  onSelectDoc: (docId: number) => void;
  onGraphMutated?: () => void;
}

export const RelationGraph: React.FC<RelationGraphProps> = ({
  graph,
  onSelectDoc,
  onGraphMutated,
}) => {
  const [expanded, setExpanded] = useState(true);
  const [hoveredId, setHoveredId] = useState<number | null>(null);
  const [linking, setLinking] = useState(false);
  const [allDocs, setAllDocs] = useState<DocumentListItem[]>([]);
  const [targetDocId, setTargetDocId] = useState<string>('');
  const [linkNote, setLinkNote] = useState('');
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    setLinking(false);
    setTargetDocId('');
    setLinkNote('');
  }, [graph?.center?.id]);

  if (!graph || !graph.center) return null;
  const { center, neighbors } = graph;

  const openLinker = async () => {
    const next = !linking;
    setLinking(next);
    if (next) {
      try {
        const res = await api.listDocuments();
        const others = res.documents.filter((d) => d.id !== center.id);
        setAllDocs(others);
        if (others.length > 0 && !targetDocId) {
          setTargetDocId(String(others[0].id));
        }
      } catch {
        setAllDocs([]);
      }
    }
  };

  const handleSaveManualLink = async (e: React.FormEvent) => {
    e.preventDefault();
    const tid = Number(targetDocId);
    if (!tid || tid === center.id) return;
    setSaving(true);
    try {
      await api.addManualEdge(center.id, tid, linkNote.trim());
      setLinking(false);
      setLinkNote('');
      onGraphMutated?.();
    } finally {
      setSaving(false);
    }
  };

  const handleRemoveManualLink = async (e: React.MouseEvent, peerId: number) => {
    e.stopPropagation();
    await api.deleteManualEdge(center.id, peerId);
    onGraphMutated?.();
  };

  const width = 360;
  const height = 196;
  const cx = width / 2;
  const cy = height / 2;
  const rx = 126;
  const ry = 66;
  const visibleNodes = neighbors.slice(0, 6);

  return (
    <section className={`graph-strip${expanded ? '' : ' is-collapsed'}`} aria-label="相关资料">
      <div className="graph-strip-header">
        <div className="graph-title-wrap">
          <GitFork size={14} className="graph-icon" aria-hidden="true" />
          <span className="graph-strip-title">相关资料</span>
          <span className="graph-count-pill">
            {neighbors.length > 0 ? `${neighbors.length} 份关联` : '暂无关联'}
          </span>
        </div>
        <div className="toolbar-group">
          <button type="button" className="btn-ghost" onClick={() => void openLinker()}>
            <Link2 size={13} />
            <span>手动关联</span>
          </button>
          <button
            type="button"
            className="btn-ghost graph-toggle-btn"
            onClick={() => setExpanded((v) => !v)}
            aria-expanded={expanded}
          >
            {expanded ? <ChevronDown size={14} /> : <ChevronUp size={14} />}
            <span>{expanded ? '收起' : '展开'}</span>
          </button>
        </div>
      </div>

      {linking && (
        <form className="manual-link-form" onSubmit={handleSaveManualLink}>
          <select
            aria-label="选择要关联的文件"
            value={targetDocId}
            onChange={(e) => setTargetDocId(e.target.value)}
          >
            {allDocs.map((d) => (
              <option key={d.id} value={d.id}>
                [{MODALITY_LABELS[d.modality]}] {d.file_name}
              </option>
            ))}
          </select>
          <input
            type="text"
            value={linkNote}
            onChange={(e) => setLinkNote(e.target.value)}
            placeholder="关联说明（可选，如：对应报错复盘）"
          />
          <button type="submit" className="btn-primary manual-link-save" disabled={saving || !targetDocId}>
            {saving ? '保存中…' : '固定关联'}
          </button>
        </form>
      )}

      {expanded &&
        (neighbors.length === 0 ? (
          <p className="graph-empty">
            当前文件暂时没有发现高度相关的其他本地资料，可点击右上角「手动关联」自行建立连接。
          </p>
        ) : (
          <div className="graph-layout">
            <svg
              className="mini-graph-svg"
              viewBox={`0 0 ${width} ${height}`}
              role="img"
              aria-label={`${center.file_name} 的关联关系示意图`}
            >
              {visibleNodes.map((n, idx) => {
                const angle = (idx / visibleNodes.length) * Math.PI * 2 - Math.PI / 2;
                const nx = cx + Math.cos(angle) * rx;
                const ny = cy + Math.sin(angle) * ry;
                const isHot = hoveredId === n.doc_id;
                const labelY = ny < cy - 20 ? ny - 18 : ny + 24;
                return (
                  <g key={n.doc_id}>
                    <line
                      x1={cx}
                      y1={cy}
                      x2={nx}
                      y2={ny}
                      className={`graph-edge-line${isHot ? ' is-hot' : ''}`}
                      strokeWidth={isHot ? 2.6 : Math.max(1.2, n.weight * 2.1)}
                      strokeDasharray={n.manual ? '4 3' : undefined}
                    />
                    <g
                      className={`graph-node-group${isHot ? ' is-hot' : ''}`}
                      onClick={() => onSelectDoc(n.doc_id)}
                      onMouseEnter={() => setHoveredId(n.doc_id)}
                      onMouseLeave={() => setHoveredId(null)}
                      tabIndex={0}
                      role="button"
                      aria-label={`跳转到关联文件 ${n.file_name}`}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          onSelectDoc(n.doc_id);
                        }
                      }}
                    >
                      <circle cx={nx} cy={ny} r={isHot ? 19 : 14} className={`graph-node-halo mod-${n.modality}`} />
                      <circle cx={nx} cy={ny} r={12} className={`graph-node mod-${n.modality}`} />
                      <text x={nx} y={labelY} textAnchor="middle" className="graph-node-label">
                        {n.file_name.length > 18 ? `${n.file_name.slice(0, 15)}…` : n.file_name}
                      </text>
                    </g>
                  </g>
                );
              })}
              <circle cx={cx} cy={cy} r={21} className={`graph-center-halo mod-${center.modality}`} />
              <circle cx={cx} cy={cy} r={15} className={`graph-center-node mod-${center.modality}`} />
              <text x={cx} y={cy + 30} textAnchor="middle" className="graph-center-label">
                {center.file_name.length > 20 ? `${center.file_name.slice(0, 17)}…` : center.file_name}
              </text>
            </svg>

            <ul className="graph-cards">
              {neighbors.map((n) => (
                <li key={n.doc_id}>
                  <button
                    type="button"
                    className={`graph-card-btn${hoveredId === n.doc_id ? ' is-hot' : ''}`}
                    onClick={() => onSelectDoc(n.doc_id)}
                    onMouseEnter={() => setHoveredId(n.doc_id)}
                    onMouseLeave={() => setHoveredId(null)}
                  >
                    <div className="graph-card-top">
                      <span className={`mod-dot mod-${n.modality}`} aria-hidden="true" />
                      <span className="graph-card-name" title={n.file_name}>
                        {n.file_name}
                      </span>
                      {n.manual && (
                        <span
                          className="unpin-icon"
                          title="取消手动关联"
                          role="button"
                          tabIndex={0}
                          onClick={(e) => void handleRemoveManualLink(e, n.doc_id)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') {
                              void handleRemoveManualLink(e as unknown as React.MouseEvent, n.doc_id);
                            }
                          }}
                        >
                          <X size={11} />
                        </span>
                      )}
                    </div>
                    <div className="graph-card-badges">
                      <span className={`graph-rel-tag${n.manual ? ' is-manual' : ''}`}>
                        {n.manual && <Pin size={10} />}
                        {RELATION_LABELS[n.relation] ?? n.relation}
                      </span>
                      <span className="graph-mod-tag">{MODALITY_LABELS[n.modality]}</span>
                    </div>
                    <div className="graph-card-evidence">{n.evidence}</div>
                  </button>
                </li>
              ))}
            </ul>
          </div>
        ))}
    </section>
  );
};
