import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  BookMarked,
  Check,
  ChevronLeft,
  ChevronRight,
  Copy,
  ExternalLink,
  Eye,
  EyeOff,
  FileCode2,
  FileText,
  Image as ImageIcon,
  Plus,
  Presentation,
  Quote,
  Radar,
  Star,
  Tag,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { api, resolveAssetUrl } from '../api';
import type {
  CollectionSummary,
  DocumentChunk,
  DocumentDetailResponse,
  GraphResponse,
  MatchedLocation,
  SimilarDocItem,
} from '../types';
import { HighlightText } from './HighlightText';
import { RelationGraph } from './RelationGraph';

interface PreviewPaneProps {
  detail: DocumentDetailResponse | null;
  graph: GraphResponse | null;
  query: string;
  activeChunkId: number | null;
  targetLine: number | null;
  targetEndLine: number | null;
  targetPage: number | null;
  matchedLocations: MatchedLocation[];
  activeMatchIndex: number;
  loading: boolean;
  onSelectDoc: (docId: number) => void;
  onStepMatch: (nextIdx: number) => void;
  onDocMetaChanged?: () => void;
}

async function copyToClipboard(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
      return true;
    } catch {
      return false;
    }
  }
}

const PdfPageViewer: React.FC<{
  docId: number;
  query: string;
  initialPage: number;
  totalPages: number;
  chunks: DocumentChunk[];
  terms: string[];
}> = ({ docId, query, initialPage, totalPages, chunks, terms }) => {
  const safeTotal = Math.max(1, totalPages);
  const [pageNum, setPageNum] = useState(Math.min(Math.max(1, initialPage), safeTotal));
  const [zoom, setZoom] = useState(1.0);
  const [imgErr, setImgErr] = useState<string | null>(null);
  const [lazyChunk, setLazyChunk] = useState<DocumentChunk | null>(null);

  useEffect(() => {
    setPageNum(Math.min(Math.max(1, initialPage), safeTotal));
    setImgErr(null);
  }, [initialPage, docId, safeTotal]);

  const preloadedChunk = useMemo(
    () => chunks.find((c) => c.page_num === pageNum) ?? null,
    [chunks, pageNum]
  );

  // Lazily fetch page text for long PDFs when flipping to a page not initially loaded
  useEffect(() => {
    if (preloadedChunk) {
      setLazyChunk(null);
      return;
    }
    const ac = new AbortController();
    api
      .getPdfPageText(docId, pageNum, query, ac.signal)
      .then((res) => setLazyChunk(res.chunk))
      .catch(() => {
        // ignore abort
      });
    return () => ac.abort();
  }, [docId, pageNum, query, preloadedChunk]);

  const pageChunk = preloadedChunk ?? lazyChunk;
  const pageImgUrl = resolveAssetUrl(`/api/documents/${docId}/pages/${pageNum}?scale=2.0`);

  return (
    <div className="pdf-viewer">
      <div className="viewer-toolbar">
        <div className="toolbar-group">
          <button
            type="button"
            className="btn-ghost nav-prev"
            onClick={() => setPageNum((p) => Math.max(1, p - 1))}
            disabled={pageNum <= 1}
          >
            <ChevronLeft size={14} className="chev-left" /> <span>上一页</span>
          </button>
          <span className="page-indicator">
            第 {pageNum} / {safeTotal} 页
          </span>
          <button
            type="button"
            className="btn-ghost nav-next"
            onClick={() => setPageNum((p) => Math.min(safeTotal, p + 1))}
            disabled={pageNum >= safeTotal}
          >
            <span>下一页</span> <ChevronRight size={14} className="chev-right" />
          </button>
        </div>
        <div className="toolbar-group">
          <button
            type="button"
            className="icon-btn"
            aria-label="缩小"
            onClick={() => setZoom((z) => Math.max(0.6, +(z - 0.15).toFixed(2)))}
          >
            <ZoomOut size={15} />
          </button>
          <span className="zoom-label">{Math.round(zoom * 100)}%</span>
          <button
            type="button"
            className="icon-btn"
            aria-label="放大"
            onClick={() => setZoom((z) => Math.min(2.0, +(z + 0.15).toFixed(2)))}
          >
            <ZoomIn size={15} />
          </button>
        </div>
      </div>

      <div className="pdf-canvas-stage">
        {imgErr ? (
          <p className="viewer-error">{imgErr}</p>
        ) : (
          <img
            src={pageImgUrl}
            alt={`PDF 第 ${pageNum} 页`}
            className="pdf-page-img"
            style={{ width: `${Math.round(zoom * 640)}px` }}
            onError={() => setImgErr('PDF 页面渲染失败')}
          />
        )}
      </div>

      {pageChunk?.raw_text && (
        <div className="extracted-box">
          <div className="extracted-label">
            第 {pageNum} 页文字内容
            {pageChunk.chunk_type === 'pdf_page_ocr' ? '（自动识别扫描页）' : ''}
          </div>
          <p className="extracted-text">
            <HighlightText text={pageChunk.raw_text} terms={terms} />
          </p>
        </div>
      )}
    </div>
  );
};

export const PreviewPane: React.FC<PreviewPaneProps> = ({
  detail,
  graph,
  query,
  activeChunkId,
  targetLine,
  targetEndLine,
  targetPage,
  matchedLocations,
  activeMatchIndex,
  loading,
  onSelectDoc,
  onStepMatch,
  onDocMetaChanged,
}) => {
  const [showBoxes, setShowBoxes] = useState(true);
  const [imgZoom, setImgZoom] = useState(1);
  const [toast, setToast] = useState<string | null>(null);
  const [starred, setStarred] = useState(false);
  const [tags, setTags] = useState<string[]>([]);
  const [addingTag, setAddingTag] = useState(false);
  const [tagDraft, setTagDraft] = useState('');
  const [showSimilar, setShowSimilar] = useState(false);
  const [similarItems, setSimilarItems] = useState<SimilarDocItem[]>([]);
  const [loadingSimilar, setLoadingSimilar] = useState(false);
  const [showColMenu, setShowColMenu] = useState(false);
  const [collections, setCollections] = useState<CollectionSummary[]>([]);
  const activeLineRef = useRef<HTMLDivElement | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const flashToast = (msg: string) => {
    setToast(msg);
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => setToast(null), 2200);
  };

  const activeChunk = useMemo(() => {
    if (!detail) return null;
    if (activeChunkId != null) {
      const found = detail.chunks.find((c) => c.id === activeChunkId);
      if (found) return found;
    }
    if (targetPage != null) {
      const byPage = detail.chunks.find((c) => c.page_num === targetPage);
      if (byPage) return byPage;
    }
    return detail.chunks[0] ?? null;
  }, [detail, activeChunkId, targetPage]);

  const highlightStart = targetLine ?? activeChunk?.start_line ?? null;
  const highlightEnd = targetEndLine ?? activeChunk?.end_line ?? highlightStart;
  const effectivePage = targetPage ?? activeChunk?.page_num ?? 1;

  useEffect(() => {
    setImgZoom(1);
    setToast(null);
    setStarred(Boolean(detail?.document.starred));
    setTags(detail?.document.tags ?? []);
    setAddingTag(false);
    setTagDraft('');
    setShowSimilar(false);
    setSimilarItems([]);
    setShowColMenu(false);
  }, [detail?.document.id, detail?.document.starred, detail?.document.tags]);

  useEffect(() => {
    if (activeLineRef.current) {
      activeLineRef.current.scrollIntoView({ block: 'center', behavior: 'smooth' });
    }
  }, [detail?.document.id, highlightStart]);

  if (loading && !detail) {
    return (
      <section className="inspector-pane empty-state">
        <p className="muted-copy">正在加载本地文件定位上下文…</p>
      </section>
    );
  }

  if (!detail) {
    return (
      <section className="inspector-pane empty-state">
        <div className="empty-card">
          <h2>点击左侧任意结果，直接定位原文件</h2>
          <p>
            代码与笔记自动滚动到对应行号，PDF 直接翻到对应页码，截图中的文字可直接点击复制，底部自动列出相关联的其他本地资料。
          </p>
        </div>
      </section>
    );
  }

  const { document: doc, full_text: fullText, terms } = detail;
  const fileUrl = resolveAssetUrl(doc.file_url);

  const handleOpenExternal = async () => {
    try {
      const res = await api.openLocalFile(doc.abs_path, {
        line: highlightStart,
        page: doc.modality === 'pdf' ? effectivePage : null,
      });
      flashToast(`已通过 ${res.handler} 打开`);
    } catch (err) {
      flashToast(err instanceof Error ? err.message : '打开失败');
    }
  };

  const handleCopySnippet = async () => {
    const content = activeChunk?.raw_text || fullText || doc.abs_path;
    const ok = await copyToClipboard(content);
    flashToast(ok ? '已复制命中片段' : '复制失败');
  };

  const handleCopyCitation = async () => {
    const locSuffix =
      doc.modality === 'pdf'
        ? ` · 第 ${effectivePage} 页`
        : highlightStart != null
          ? `:${highlightStart}${highlightEnd && highlightEnd !== highlightStart ? `-${highlightEnd}` : ''}`
          : '';
    const lineAnchor = highlightStart != null ? `#L${highlightStart}` : '';
    const encodedPath = encodeURI(doc.abs_path);
    const snippet = (activeChunk?.raw_text ?? '').trim().slice(0, 180).replace(/\s+/g, ' ');
    const md = `[${doc.file_name}${locSuffix}](file://${encodedPath}${lineAnchor})${
      snippet ? `\n> ${snippet}` : ''
    }`;
    const ok = await copyToClipboard(md);
    flashToast(ok ? '已复制 Markdown 引用' : '复制失败');
  };

  const handleToggleStar = async () => {
    const next = !starred;
    setStarred(next);
    try {
      await api.setDocumentStar(doc.id, next);
      flashToast(next ? '已加入收藏' : '已取消收藏');
      onDocMetaChanged?.();
    } catch {
      setStarred(!next);
    }
  };

  const handleAddTag = async (e: React.FormEvent) => {
    e.preventDefault();
    const clean = tagDraft.trim().replace(/^#+/, '');
    if (!clean) {
      setAddingTag(false);
      return;
    }
    const nextTags = [...new Set([...tags, clean])];
    setTagDraft('');
    setAddingTag(false);
    try {
      const res = await api.setDocumentTags(doc.id, nextTags);
      setTags(res.tags);
      flashToast(`已添加标签 #${clean}`);
      onDocMetaChanged?.();
    } catch {
      flashToast('保存标签失败');
    }
  };

  const handleRemoveTag = async (targetTag: string) => {
    const nextTags = tags.filter((t) => t !== targetTag);
    try {
      const res = await api.setDocumentTags(doc.id, nextTags);
      setTags(res.tags);
      onDocMetaChanged?.();
    } catch {
      flashToast('移除标签失败');
    }
  };

  const handleToggleSimilar = async () => {
    const next = !showSimilar;
    setShowSimilar(next);
    if (next && similarItems.length === 0) {
      setLoadingSimilar(true);
      try {
        const res = await api.findSimilarDocuments(doc.id, 6);
        setSimilarItems(res.similar);
      } catch {
        flashToast('加载相似内容失败');
      } finally {
        setLoadingSimilar(false);
      }
    }
  };

  const handleToggleColMenu = async () => {
    const next = !showColMenu;
    setShowColMenu(next);
    if (next) {
      try {
        const res = await api.listCollections();
        setCollections(res.collections);
      } catch {
        setCollections([]);
      }
    }
  };

  const handleAddToCollection = async (col: CollectionSummary) => {
    setShowColMenu(false);
    try {
      await api.addCollectionItem(col.id, doc.id);
      flashToast(`已加入专题「${col.name}」`);
    } catch {
      flashToast('加入专题失败');
    }
  };

  const handleQuickCreateCollection = async () => {
    const name = window.prompt('输入新专题名称（如：期末复习 / 报错排查）：');
    if (!name || !name.trim()) return;
    setShowColMenu(false);
    try {
      const res = await api.createCollection({ name: name.trim() });
      await api.addCollectionItem(res.collection.id, doc.id);
      flashToast(`已创建并加入专题「${res.collection.name}」`);
    } catch {
      flashToast('创建专题失败');
    }
  };

  const hasMultiMatch = matchedLocations.length > 1;

  return (
    <section className="inspector-pane" aria-label="精准定位预览">
      <header className="inspector-header">
        <div className="inspector-meta">
          <div className="inspector-title-row">
            {doc.modality === 'code' && <FileCode2 size={17} className="mod-icon mod-code" />}
            {doc.modality === 'markdown' && <FileText size={17} className="mod-icon mod-markdown" />}
            {doc.modality === 'pdf' && <FileText size={17} className="mod-icon mod-pdf" />}
            {doc.modality === 'office' && <Presentation size={17} className="mod-icon mod-office" />}
            {doc.modality === 'image' && <ImageIcon size={17} className="mod-icon mod-image" />}
            <h2 className="inspector-title">{doc.title || doc.file_name}</h2>
            {highlightStart != null && doc.language !== 'jupyter' && doc.modality !== 'office' && (
              <span className="loc-pill">
                第 {highlightStart}
                {highlightEnd && highlightEnd !== highlightStart ? `–${highlightEnd}` : ''} 行
              </span>
            )}
            {doc.language === 'jupyter' && highlightStart != null && (
              <span className="loc-pill">Cell {highlightStart}</span>
            )}
            {(doc.modality === 'pdf' || (doc.modality === 'office' && doc.language === 'pptx')) && (
              <span className="loc-pill">
                {doc.language === 'pptx' ? `幻灯片第 ${effectivePage} 页` : `第 ${effectivePage} 页`}
              </span>
            )}
          </div>
          <div className="inspector-path" title={doc.abs_path}>
            {doc.rel_path}
          </div>
          <div className="tag-editor-row">
            <Tag size={12} className="tag-row-icon" aria-hidden="true" />
            {tags.map((t) => (
              <span key={t} className="tag-pill">
                #{t}
                <button
                  type="button"
                  className="tag-remove-btn"
                  aria-label={`移除标签 ${t}`}
                  onClick={() => void handleRemoveTag(t)}
                >
                  <X size={10} />
                </button>
              </span>
            ))}
            {addingTag ? (
              <form className="tag-inline-form" onSubmit={handleAddTag}>
                <input
                  type="text"
                  value={tagDraft}
                  onChange={(e) => setTagDraft(e.target.value)}
                  onBlur={() => {
                    if (!tagDraft.trim()) setAddingTag(false);
                  }}
                  placeholder="输入标签回车…"
                  autoFocus
                />
              </form>
            ) : (
              <button
                type="button"
                className="tag-add-btn"
                onClick={() => setAddingTag(true)}
              >
                <Plus size={11} />
                <span>加标签</span>
              </button>
            )}
          </div>
        </div>

        <div className="inspector-actions">
          {toast && (
            <span className="open-notice" role="status">
              <Check size={12} /> {toast}
            </span>
          )}
          <button
            type="button"
            className={`icon-btn star-toggle-btn${starred ? ' is-starred' : ''}`}
            title={starred ? '取消收藏' : '星标收藏'}
            aria-label={starred ? '取消收藏' : '星标收藏'}
            aria-pressed={starred}
            onClick={() => void handleToggleStar()}
          >
            <Star size={16} fill={starred ? 'currentColor' : 'none'} />
          </button>
          <button
            type="button"
            className={`btn-ghost${showSimilar ? ' active' : ''}`}
            title="跨模态相似内容雷达"
            onClick={() => void handleToggleSimilar()}
          >
            <Radar size={14} />
            <span>相似雷达</span>
          </button>
          <div className="col-menu-wrap">
            <button
              type="button"
              className="btn-ghost"
              title="将当前资料加入专题合集"
              onClick={() => void handleToggleColMenu()}
            >
              <BookMarked size={14} />
              <span>加入专题</span>
            </button>
            {showColMenu && (
              <div className="col-dropdown" role="menu">
                {collections.map((c) => {
                  const already = c.doc_ids.includes(doc.id);
                  return (
                    <button
                      key={c.id}
                      type="button"
                      className="col-dropdown-item"
                      onClick={() => void handleAddToCollection(c)}
                    >
                      <span className="cluster-dot" style={{ background: c.color }} />
                      <span>{c.name}</span>
                      {already && <Check size={12} />}
                    </button>
                  );
                })}
                <button
                  type="button"
                  className="col-dropdown-item is-new"
                  onClick={() => void handleQuickCreateCollection()}
                >
                  <Plus size={12} />
                  <span>新建专题并加入…</span>
                </button>
              </div>
            )}
          </div>
          <button
            type="button"
            className="btn-ghost"
            title="复制命中片段原文"
            onClick={() => void handleCopySnippet()}
          >
            <Copy size={14} />
            <span>复制片段</span>
          </button>
          <button
            type="button"
            className="btn-ghost"
            title="复制带行号/页码的 Markdown 引用"
            onClick={() => void handleCopyCitation()}
          >
            <Quote size={14} />
            <span>引用</span>
          </button>
          <button
            type="button"
            className="btn-secondary btn-open-external"
            onClick={() => void handleOpenExternal()}
          >
            <ExternalLink size={14} className="ext-icon" />
            <span>
              {doc.modality === 'code' && highlightStart != null
                ? `编辑器跳至 L${highlightStart}`
                : '系统打开原文件'}
            </span>
          </button>
        </div>
      </header>

      {showSimilar && (
        <div className="similar-radar-drawer" role="region" aria-label="跨模态相似内容雷达">
          <div className="similar-radar-head">
            <span>
              <Radar size={13} /> 与当前文件语义最接近的跨模态资料
            </span>
            <button type="button" className="icon-btn" onClick={() => setShowSimilar(false)}>
              <X size={13} />
            </button>
          </div>
          {loadingSimilar ? (
            <p className="muted-copy">正在计算端侧向量相似度…</p>
          ) : similarItems.length === 0 ? (
            <p className="muted-copy">暂无其他相似资料。</p>
          ) : (
            <ul className="similar-radar-list">
              {similarItems.map((s) => (
                <li key={s.doc_id}>
                  <button
                    type="button"
                    className="similar-radar-card"
                    onClick={() => onSelectDoc(s.doc_id)}
                  >
                    <div className="similar-radar-top">
                      <span className={`mod-dot mod-${s.modality}`} />
                      <span className="similar-radar-name">{s.file_name}</span>
                      <span className="similar-radar-score">
                        {Math.max(0, Math.round(s.similarity * 100))}%
                      </span>
                    </div>
                    <div className="similar-radar-snippet">{s.snippet.slice(0, 95)}</div>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}

      {hasMultiMatch && (
        <div className="multi-match-bar" role="region" aria-label="同文档多处命中导航">
          <span className="multi-match-label">
            本文件共命中 <strong>{matchedLocations.length}</strong> 处（当前第{' '}
            {activeMatchIndex + 1} 处
            {matchedLocations[activeMatchIndex]?.page_num != null
              ? ` · 第 ${matchedLocations[activeMatchIndex].page_num} 页`
              : matchedLocations[activeMatchIndex]?.start_line != null
                ? ` · 第 ${matchedLocations[activeMatchIndex].start_line} 行`
                : ''}
            ）
          </span>
          <div className="toolbar-group">
            <button
              type="button"
              className="btn-ghost nav-prev"
              onClick={() =>
                onStepMatch(
                  (activeMatchIndex - 1 + matchedLocations.length) % matchedLocations.length
                )
              }
            >
              <ChevronLeft size={14} className="chev-left" />
              <span>上一处</span>
            </button>
            <button
              type="button"
              className="btn-ghost nav-next"
              onClick={() => onStepMatch((activeMatchIndex + 1) % matchedLocations.length)}
            >
              <span>下一处</span>
              <ChevronRight size={14} className="chev-right" />
            </button>
          </div>
        </div>
      )}

      <div className="inspector-body">
        {doc.language === 'jupyter' && (
          <div className="structured-viewer" role="region" aria-label="Jupyter Notebook 预览">
            {detail.chunks.map((c) => {
              const cellNum = c.bbox_data?.cell_num ?? c.start_line ?? c.chunk_index + 1;
              const cellType = c.bbox_data?.cell_type ?? 'code';
              const isMatched = activeChunk?.id === c.id;
              return (
                <article
                  key={c.id}
                  ref={isMatched ? activeLineRef : undefined}
                  className={`struct-card${isMatched ? ' is-matched' : ''}`}
                >
                  <div className="struct-card-head">
                    <span className="struct-badge">Cell {cellNum}</span>
                    <span className="struct-sub">
                      {cellType === 'markdown' ? 'Markdown 说明' : 'Python 代码'}
                    </span>
                  </div>
                  <pre className={cellType === 'markdown' ? 'struct-prose' : 'struct-code'}>
                    <HighlightText text={c.bbox_data?.source ?? c.raw_text} terms={terms} />
                  </pre>
                  {c.bbox_data?.output && (
                    <div className="struct-notes">
                      <div className="struct-notes-label">运行输出</div>
                      <pre className="struct-code">
                        <HighlightText text={c.bbox_data.output} terms={terms} />
                      </pre>
                    </div>
                  )}
                </article>
              );
            })}
          </div>
        )}

        {doc.modality === 'office' && doc.language === 'pptx' && (
          <div className="structured-viewer" role="region" aria-label="PPT 幻灯片预览">
            {detail.chunks.map((c) => {
              const slideNum = c.page_num ?? c.chunk_index + 1;
              const isMatched =
                activeChunk?.id === c.id || (targetPage != null && slideNum === targetPage);
              return (
                <article
                  key={c.id}
                  ref={isMatched ? activeLineRef : undefined}
                  className={`struct-card slide-card${isMatched ? ' is-matched' : ''}`}
                >
                  <div className="struct-card-head">
                    <span className="struct-badge">幻灯片 {slideNum}</span>
                    {c.bbox_data?.slide_title && (
                      <span className="struct-title">
                        <HighlightText text={c.bbox_data.slide_title} terms={terms} />
                      </span>
                    )}
                  </div>
                  <p className="struct-prose">
                    <HighlightText text={c.bbox_data?.body || c.raw_text} terms={terms} />
                  </p>
                  {c.bbox_data?.notes && (
                    <div className="struct-notes">
                      <div className="struct-notes-label">演讲者备注</div>
                      <p className="struct-prose">
                        <HighlightText text={c.bbox_data.notes} terms={terms} />
                      </p>
                    </div>
                  )}
                </article>
              );
            })}
          </div>
        )}

        {doc.modality === 'office' && doc.language !== 'pptx' && (
          <div className="structured-viewer" role="region" aria-label="Word 文档预览">
            {detail.chunks.map((c) => {
              const isMatched = activeChunk?.id === c.id;
              return (
                <article
                  key={c.id}
                  ref={isMatched ? activeLineRef : undefined}
                  className={`struct-card${isMatched ? ' is-matched' : ''}`}
                >
                  {c.symbol_name && (
                    <div className="struct-card-head">
                      <span className="struct-title">{c.symbol_name}</span>
                    </div>
                  )}
                  <p className="struct-prose">
                    <HighlightText text={c.raw_text} terms={terms} />
                  </p>
                </article>
              );
            })}
          </div>
        )}

        {(doc.modality === 'code' || doc.modality === 'markdown') && doc.language !== 'jupyter' && (
          <div className="code-viewer" role="region" aria-label="文本与代码预览">
            {(fullText ?? activeChunk?.raw_text ?? '').split('\n').map((lineText, idx) => {
              const lineNo = idx + 1;
              const isMatched =
                highlightStart != null &&
                highlightEnd != null &&
                lineNo >= highlightStart &&
                lineNo <= highlightEnd;
              const isAnchor = highlightStart != null && lineNo === highlightStart;
              return (
                <div
                  key={lineNo}
                  ref={isAnchor ? activeLineRef : undefined}
                  className={`code-line${isMatched ? ' matched-line' : ''}`}
                >
                  <span className="line-num">{lineNo}</span>
                  <span className="line-content">
                    <HighlightText text={lineText || ' '} terms={terms} />
                  </span>
                </div>
              );
            })}
          </div>
        )}

        {doc.modality === 'pdf' && (
          <PdfPageViewer
            docId={doc.id}
            query={query}
            initialPage={effectivePage}
            totalPages={doc.page_count ?? Math.max(1, detail.chunks.length)}
            chunks={detail.chunks}
            terms={terms}
          />
        )}

        {doc.modality === 'image' && (
          <div className="image-viewer">
            <div className="viewer-toolbar">
              <div className="toolbar-group">
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => setShowBoxes((v) => !v)}
                >
                  {showBoxes ? <EyeOff size={14} /> : <Eye size={14} />}
                  <span>{showBoxes ? '隐藏文字框选' : '显示文字框选'}</span>
                </button>
                {showBoxes && (
                  <span className="toolbar-hint">点击图中任意文字框可直接复制</span>
                )}
              </div>
              <div className="toolbar-group">
                <button
                  type="button"
                  className="icon-btn"
                  aria-label="缩小图片"
                  onClick={() => setImgZoom((z) => Math.max(0.5, +(z - 0.2).toFixed(2)))}
                >
                  <ZoomOut size={15} />
                </button>
                <span className="zoom-label">{Math.round(imgZoom * 100)}%</span>
                <button
                  type="button"
                  className="icon-btn"
                  aria-label="放大图片"
                  onClick={() => setImgZoom((z) => Math.min(2.4, +(z + 0.2).toFixed(2)))}
                >
                  <ZoomIn size={15} />
                </button>
              </div>
            </div>

            <div className="image-stage">
              <div
                className="image-overlay-wrap"
                style={{ width: imgZoom === 1 ? undefined : `${Math.round(imgZoom * 100)}%` }}
              >
                <img src={fileUrl} alt={doc.file_name} className="preview-img" />
                {showBoxes && activeChunk?.bbox_data?.boxes && activeChunk.bbox_data.boxes.length > 0 && (
                  <svg
                    className="ocr-svg-overlay is-interactive"
                    viewBox={`0 0 ${activeChunk.bbox_data.width ?? 100} ${activeChunk.bbox_data.height ?? 100}`}
                    preserveAspectRatio="none"
                    aria-label="可点击复制的 OCR 文本识别框"
                  >
                    {(activeChunk.bbox_data.boxes ?? []).map((b, idx) => {
                      const matched = terms.some((t) =>
                        b.text.toLowerCase().includes(t.toLowerCase())
                      );
                      return (
                        <rect
                          key={idx}
                          x={b.x}
                          y={b.y}
                          width={b.w}
                          height={b.h}
                          className={matched ? 'ocr-box-hit' : 'ocr-box'}
                          onClick={async () => {
                            const ok = await copyToClipboard(b.text);
                            flashToast(ok ? '已复制该行文字' : '复制失败');
                          }}
                        >
                          <title>{`点击复制：${b.text}`}</title>
                        </rect>
                      );
                    })}
                  </svg>
                )}
              </div>
            </div>

            {activeChunk && (
              <div className="extracted-box">
                <div className="extracted-label">
                  {activeChunk.raw_text.includes('[视觉信息]')
                    ? '图片文字与视觉信息描述'
                    : (activeChunk.bbox_data?.boxes?.length ?? 0) > 0
                      ? `图片中识别出的文字（共 ${activeChunk.bbox_data?.boxes?.length ?? 0} 处）`
                      : '图片视觉信息与语义描述'}
                </div>
                <pre className="extracted-pre">
                  <HighlightText
                    text={activeChunk.raw_text}
                    spans={activeChunk.highlight_spans}
                    terms={terms}
                  />
                </pre>
              </div>
            )}
          </div>
        )}
      </div>

      <RelationGraph
        graph={graph}
        onSelectDoc={onSelectDoc}
        onGraphMutated={onDocMetaChanged}
      />
    </section>
  );
};
