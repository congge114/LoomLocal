import React, { useCallback, useEffect, useState } from 'react';
import {
  AlertCircle,
  BookMarked,
  Calendar,
  Check,
  Copy,
  Download,
  ExternalLink,
  FolderPlus,
  Layers,
  Network,
  Plus,
  RefreshCw,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { api } from '../api';
import type {
  CollectionDetail,
  CollectionSummary,
  InsightsResponse,
  Modality,
  TimelineResponse,
} from '../types';

const MODALITY_LABELS: Record<string, string> = {
  code: '代码',
  markdown: '笔记',
  pdf: 'PDF',
  office: '课件/文档',
  image: '截图',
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

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

interface InsightsViewProps {
  onOpenDocument: (docId: number) => void;
  onOpenInGraph: () => void;
  onAskTopic: (question: string) => void;
}

export const InsightsView: React.FC<InsightsViewProps> = ({
  onOpenDocument,
  onOpenInGraph,
  onAskTopic,
}) => {
  const [subTab, setSubTab] = useState<'clusters' | 'timeline' | 'collections'>('clusters');
  const [insights, setInsights] = useState<InsightsResponse | null>(null);
  const [timeline, setTimeline] = useState<TimelineResponse | null>(null);
  const [granularity, setGranularity] = useState<'day' | 'month'>('day');
  const [timelineMod, setTimelineMod] = useState<Modality | 'all'>('all');

  const [collections, setCollections] = useState<CollectionSummary[]>([]);
  const [selectedColId, setSelectedColId] = useState<number | null>(null);
  const [colDetail, setColDetail] = useState<CollectionDetail | null>(null);
  const [newColName, setNewColName] = useState('');
  const [newColDesc, setNewColDesc] = useState('');
  const [exportMd, setExportMd] = useState<string | null>(null);
  const [copiedExport, setCopiedExport] = useState(false);

  const [loading, setLoading] = useState(true);

  const loadAll = useCallback(async () => {
    setLoading(true);
    try {
      const [ins, tl, cols] = await Promise.all([
        api.getInsights(),
        api.getTimeline({
          granularity,
          modality: timelineMod === 'all' ? null : timelineMod,
          limit: 160,
        }),
        api.listCollections(),
      ]);
      setInsights(ins);
      setTimeline(tl);
      setCollections(cols.collections);
      if (cols.collections.length > 0 && selectedColId == null) {
        setSelectedColId(cols.collections[0].id);
      }
    } finally {
      setLoading(false);
    }
  }, [granularity, timelineMod, selectedColId]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  useEffect(() => {
    if (selectedColId == null) {
      setColDetail(null);
      setExportMd(null);
      return;
    }
    api
      .getCollectionDetail(selectedColId)
      .then((d) => {
        setColDetail(d);
        setExportMd(null);
      })
      .catch(() => setColDetail(null));
  }, [selectedColId]);

  const handleCreateCollection = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newColName.trim()) return;
    const color = CLUSTER_COLORS[collections.length % CLUSTER_COLORS.length];
    const res = await api.createCollection({
      name: newColName.trim(),
      description: newColDesc.trim(),
      color,
    });
    setNewColName('');
    setNewColDesc('');
    setCollections((prev) => [res.collection, ...prev]);
    setSelectedColId(res.collection.id);
  };

  const handleDeleteCollection = async (id: number) => {
    await api.deleteCollection(id);
    setCollections((prev) => prev.filter((c) => c.id !== id));
    if (selectedColId === id) {
      setSelectedColId(null);
    }
  };

  const handleRemoveFromCollection = async (colId: number, docId: number) => {
    await api.removeCollectionItem(colId, docId);
    const updated = await api.getCollectionDetail(colId);
    setColDetail(updated);
    const cols = await api.listCollections();
    setCollections(cols.collections);
  };

  const handleExportCollection = async (colId: number) => {
    const res = await api.exportCollectionMarkdown(colId);
    setExportMd(res.markdown);
  };

  const handleCopyExport = async () => {
    if (!exportMd) return;
    try {
      await navigator.clipboard.writeText(exportMd);
      setCopiedExport(true);
      window.setTimeout(() => setCopiedExport(false), 1800);
    } catch {
      // ignore
    }
  };

  const handleDownloadExport = () => {
    if (!exportMd || !colDetail) return;
    const blob = new Blob([exportMd], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${colDetail.name}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const summary = insights?.summary;
  const maxBucket = Math.max(1, ...(timeline?.buckets.map((b) => b.count) ?? [1]));

  return (
    <div className="insights-shell">
      <div className="insights-top-bar">
        <div className="view-switch" role="tablist" aria-label="洞察子视图">
          <button
            type="button"
            role="tab"
            aria-selected={subTab === 'clusters'}
            className={`view-switch-btn${subTab === 'clusters' ? ' active' : ''}`}
            onClick={() => setSubTab('clusters')}
          >
            <Layers size={13} />
            <span>主题星团与体检</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={subTab === 'timeline'}
            className={`view-switch-btn${subTab === 'timeline' ? ' active' : ''}`}
            onClick={() => setSubTab('timeline')}
          >
            <Calendar size={13} />
            <span>时光河流</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={subTab === 'collections'}
            className={`view-switch-btn${subTab === 'collections' ? ' active' : ''}`}
            onClick={() => setSubTab('collections')}
          >
            <BookMarked size={13} />
            <span>专题合集 ({collections.length})</span>
          </button>
        </div>

        <button type="button" className="btn-ghost" onClick={() => void loadAll()}>
          <RefreshCw size={13} className={loading ? 'spin' : ''} />
          <span>刷新分析</span>
        </button>
      </div>

      <div className="insights-body">
        {summary && (
          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">已索引本地资料</div>
              <div className="kpi-value">{summary.total_docs}</div>
              <div className="kpi-sub">
                {summary.total_chunks} 个语义片段 · {formatBytes(summary.total_bytes)}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">自动主题星团</div>
              <div className="kpi-value">{summary.cluster_count}</div>
              <div className="kpi-sub">纯端侧向量聚类自动发现</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">知识图谱连接</div>
              <div className="kpi-value">{summary.auto_edges + summary.manual_edges}</div>
              <div className="kpi-sub">
                自动 {summary.auto_edges} 条 · 手动固定 {summary.manual_edges} 条
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">收藏与标签</div>
              <div className="kpi-value">
                ★ {summary.starred_count} / #{summary.tag_count}
              </div>
              <div className="kpi-sub">
                {insights?.islands.length ?? 0} 份待关联孤立资料
              </div>
            </div>
          </div>
        )}

        {subTab === 'clusters' && insights && (
          <div className="insights-grid-two">
            <section className="insight-panel">
              <div className="insight-panel-head">
                <h3>端侧语义主题星团（{insights.clusters.length}）</h3>
                <button type="button" className="btn-ghost" onClick={onOpenInGraph}>
                  <Network size={13} />
                  <span>在知识图谱中查看</span>
                </button>
              </div>
              <div className="cluster-cards">
                {insights.clusters.map((c) => {
                  const accent = CLUSTER_COLORS[c.color_index % CLUSTER_COLORS.length];
                  return (
                    <div
                      key={c.id}
                      className="cluster-card"
                      style={{ borderLeftColor: accent }}
                    >
                      <div className="cluster-card-top">
                        <div className="cluster-title">
                          <span className="cluster-dot" style={{ background: accent }} />
                          <strong>{c.label}</strong>
                          <span className="cluster-count">{c.count} 份</span>
                        </div>
                        <button
                          type="button"
                          className="btn-ghost"
                          onClick={() => onAskTopic(`总结关于「${c.label}」的所有核心要点与关联资料`)}
                        >
                          <Sparkles size={12} />
                          <span>问此主题</span>
                        </button>
                      </div>
                      <div className="cluster-keywords">
                        {c.keywords.slice(0, 6).map((kw) => (
                          <span key={kw} className="tag-pill">
                            {kw}
                          </span>
                        ))}
                      </div>
                      <ul className="cluster-doc-list">
                        {c.documents.slice(0, 5).map((d) => (
                          <li key={d.id}>
                            <button
                              type="button"
                              className="cluster-doc-btn"
                              onClick={() => onOpenDocument(d.id)}
                            >
                              <span className={`mod-dot mod-${d.modality}`} />
                              <span className="cluster-doc-name">{d.file_name}</span>
                              <ExternalLink size={11} />
                            </button>
                          </li>
                        ))}
                      </ul>
                    </div>
                  );
                })}
              </div>
            </section>

            <div className="insights-side-col">
              <section className="insight-panel">
                <div className="insight-panel-head">
                  <h3>高频核心实体 / 符号</h3>
                </div>
                {insights.top_entities.length === 0 ? (
                  <p className="muted-copy">暂无高频实体。</p>
                ) : (
                  <div className="entity-cloud">
                    {insights.top_entities.map((ent, idx) => (
                      <span key={`${ent.name}-${idx}`} className="entity-chip">
                        <span>{ent.name}</span>
                        <span className="entity-chip-cnt">{ent.doc_count}</span>
                      </span>
                    ))}
                  </div>
                )}
              </section>

              <section className="insight-panel">
                <div className="insight-panel-head">
                  <h3>重复与近似内容雷达（{insights.duplicates.length}）</h3>
                </div>
                {insights.duplicates.length === 0 ? (
                  <p className="muted-copy">未发现重复或高度冗余的本地文档，资料库非常整洁。</p>
                ) : (
                  <ul className="dup-list">
                    {insights.duplicates.slice(0, 6).map((grp, idx) => (
                      <li key={idx} className="dup-item">
                        <div className="dup-badge-row">
                          <span className="dup-badge">
                            {grp.type === 'exact'
                              ? '完全相同'
                              : `语义相似 ${Math.round(grp.similarity * 100)}%`}
                          </span>
                        </div>
                        <div className="dup-docs">
                          {grp.documents.map((d) => (
                            <button
                              key={d.id}
                              type="button"
                              className="cluster-doc-btn"
                              onClick={() => onOpenDocument(d.id)}
                            >
                              <span className={`mod-dot mod-${d.modality}`} />
                              <span>{d.file_name}</span>
                            </button>
                          ))}
                        </div>
                      </li>
                    ))}
                  </ul>
                )}
              </section>

              <section className="insight-panel">
                <div className="insight-panel-head">
                  <h3>
                    <AlertCircle size={14} /> 知识孤岛（{insights.islands.length}）
                  </h3>
                </div>
                {insights.islands.length === 0 ? (
                  <p className="muted-copy">太棒了！所有本地资料都已融入知识图谱网络。</p>
                ) : (
                  <ul className="cluster-doc-list">
                    {insights.islands.slice(0, 8).map((d) => (
                      <li key={d.id}>
                        <button
                          type="button"
                          className="cluster-doc-btn"
                          onClick={() => onOpenDocument(d.id)}
                        >
                          <span className={`mod-dot mod-${d.modality}`} />
                          <span className="cluster-doc-name">{d.file_name}</span>
                          <span className="island-hint">去关联</span>
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </section>
            </div>
          </div>
        )}

        {subTab === 'timeline' && timeline && (
          <section className="insight-panel timeline-panel">
            <div className="insight-panel-head">
              <div className="toolbar-group">
                <h3>语义时光河流</h3>
                <div className="scope-bar">
                  <button
                    type="button"
                    className={`filter-chip${granularity === 'day' ? ' active' : ''}`}
                    onClick={() => setGranularity('day')}
                  >
                    按天
                  </button>
                  <button
                    type="button"
                    className={`filter-chip${granularity === 'month' ? ' active' : ''}`}
                    onClick={() => setGranularity('month')}
                  >
                    按月
                  </button>
                </div>
              </div>
              <div className="scope-bar">
                {(['all', 'code', 'markdown', 'pdf', 'office', 'image'] as const).map((m) => (
                  <button
                    key={m}
                    type="button"
                    className={`filter-chip${timelineMod === m ? ' active' : ''}`}
                    onClick={() => setTimelineMod(m)}
                  >
                    {m === 'all' ? '全部' : MODALITY_LABELS[m]}
                  </button>
                ))}
              </div>
            </div>

            {timeline.buckets.length > 0 && (
              <div className="timeline-bars" role="img" aria-label="文档时间分布图">
                {[...timeline.buckets].reverse().map((b) => (
                  <div key={b.key} className="tl-bar-col" title={`${b.key}：${b.count} 份资料`}>
                    <div
                      className="tl-bar-fill"
                      style={{ height: `${Math.max(14, Math.round((b.count / maxBucket) * 86))}px` }}
                    >
                      <span>{b.count}</span>
                    </div>
                    <span className="tl-bar-label">{b.key.slice(-5)}</span>
                  </div>
                ))}
              </div>
            )}

            <ul className="timeline-river">
              {timeline.items.map((item) => (
                <li key={item.id}>
                  <button
                    type="button"
                    className="tl-item-btn"
                    onClick={() => onOpenDocument(item.id)}
                  >
                    <span className="tl-date">
                      {new Date(item.modified_at * 1000).toLocaleDateString('zh-CN')}
                    </span>
                    <span className={`mod-dot mod-${item.modality}`} />
                    <span className="tl-name">{item.title || item.file_name}</span>
                    <span className="tl-cluster-pill">{item.cluster_label}</span>
                    <span className="tl-edge-cnt">{item.edge_count} 条关联</span>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        )}

        {subTab === 'collections' && (
          <div className="collections-grid">
            <section className="insight-panel">
              <div className="insight-panel-head">
                <h3>
                  <FolderPlus size={14} /> 我的专题合集
                </h3>
              </div>

              <form className="col-create-form" onSubmit={(e) => void handleCreateCollection(e)}>
                <input
                  type="text"
                  value={newColName}
                  onChange={(e) => setNewColName(e.target.value)}
                  placeholder="新建专题名（如：期中线性代数复习 / KMP 报错复盘）"
                />
                <input
                  type="text"
                  value={newColDesc}
                  onChange={(e) => setNewColDesc(e.target.value)}
                  placeholder="简介（可选）"
                />
                <button type="submit" className="btn-primary" disabled={!newColName.trim()}>
                  <Plus size={14} />
                  <span>创建</span>
                </button>
              </form>

              {collections.length === 0 ? (
                <p className="muted-copy">
                  还没有专题合集。创建后可在任意文件预览页点击「加入专题」，并一键导出 Markdown 知识报告。
                </p>
              ) : (
                <ul className="col-list">
                  {collections.map((c) => (
                    <li key={c.id}>
                      <button
                        type="button"
                        className={`col-card-btn${selectedColId === c.id ? ' is-active' : ''}`}
                        onClick={() => setSelectedColId(c.id)}
                      >
                        <span className="cluster-dot" style={{ background: c.color }} />
                        <div className="col-card-info">
                          <strong>{c.name}</strong>
                          <span>{c.item_count} 份资料</span>
                        </div>
                        <span
                          role="button"
                          tabIndex={0}
                          className="ask-history-del"
                          aria-label={`删除专题 ${c.name}`}
                          onClick={(e) => {
                            e.stopPropagation();
                            void handleDeleteCollection(c.id);
                          }}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') {
                              e.stopPropagation();
                              void handleDeleteCollection(c.id);
                            }
                          }}
                        >
                          <Trash2 size={13} />
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </section>

            <section className="insight-panel">
              {colDetail ? (
                <>
                  <div className="insight-panel-head">
                    <div>
                      <h3>{colDetail.name}</h3>
                      {colDetail.description && (
                        <p className="muted-copy">{colDetail.description}</p>
                      )}
                    </div>
                    <button
                      type="button"
                      className="btn-primary"
                      onClick={() => void handleExportCollection(colDetail.id)}
                    >
                      <Download size={14} />
                      <span>生成 Markdown 知识包</span>
                    </button>
                  </div>

                  {colDetail.documents.length === 0 ? (
                    <p className="muted-copy">
                      当前专题还没有加入资料。打开任意文件后，点击顶部「加入专题」即可收集到这里。
                    </p>
                  ) : (
                    <ul className="cluster-doc-list">
                      {colDetail.documents.map((d) => (
                        <li key={d.id} className="col-doc-row">
                          <button
                            type="button"
                            className="cluster-doc-btn"
                            onClick={() => onOpenDocument(d.id)}
                          >
                            <span className={`mod-dot mod-${d.modality}`} />
                            <span className="cluster-doc-name">{d.file_name}</span>
                            <span className="muted-copy">{d.rel_path}</span>
                          </button>
                          <button
                            type="button"
                            className="icon-btn"
                            title="移出专题"
                            onClick={() => void handleRemoveFromCollection(colDetail.id, d.id)}
                          >
                            <Trash2 size={13} />
                          </button>
                        </li>
                      ))}
                    </ul>
                  )}

                  {exportMd && (
                    <div className="col-export-box">
                      <div className="col-export-bar">
                        <span>已生成本地 Markdown 专题报告</span>
                        <div className="toolbar-group">
                          <button type="button" className="btn-ghost" onClick={() => void handleCopyExport()}>
                            {copiedExport ? <Check size={13} /> : <Copy size={13} />}
                            <span>{copiedExport ? '已复制' : '复制全文'}</span>
                          </button>
                          <button type="button" className="btn-secondary" onClick={handleDownloadExport}>
                            <Download size={13} />
                            <span>下载 .md</span>
                          </button>
                        </div>
                      </div>
                      <pre className="col-export-pre">{exportMd}</pre>
                    </div>
                  )}
                </>
              ) : (
                <p className="muted-copy">在左侧创建或选择一个专题合集以管理资料并导出报告。</p>
              )}
            </section>
          </div>
        )}
      </div>
    </div>
  );
};
