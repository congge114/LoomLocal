import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  ArrowRight,
  BookOpen,
  Check,
  Clock,
  Copy,
  Cpu,
  FileCode2,
  FileText,
  History,
  Image as ImageIcon,
  Presentation,
  Send,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { api } from '../api';
import type {
  AskCitation,
  AskHistoryItem,
  DocumentDetailResponse,
  GraphResponse,
} from '../types';
import { PreviewPane } from './PreviewPane';

const ASK_EXAMPLES = [
  '总结 C++ KMP 字符串匹配越界报错原因、对应源码位置与排查笔记',
  '整理特征值正交化的讲义核心结论、白板推导和实验代码',
  '梳理 Transformer 位置编码课件要点与系统架构流程',
];

interface AskStudioViewProps {
  initialQuestion?: string | null;
  onConsumeInitialQuestion?: () => void;
  onJumpToSearchDoc: (docId: number) => void;
  onDocMetaChanged?: () => void;
}

function renderInlineWithCitations(
  text: string,
  citations: AskCitation[],
  activeCid: number | null,
  onClickCitation: (c: AskCitation) => void
): React.ReactNode {
  const citMap = new Map<number, AskCitation>();
  for (const c of citations) citMap.set(c.cid, c);

  // Split on [1], [2], **bold**, and `code`
  const parts = text.split(/(\[\d+\]|\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, idx) => {
    const citMatch = /^\[(\d+)\]$/.exec(part);
    if (citMatch) {
      const cid = Number(citMatch[1]);
      const cit = citMap.get(cid);
      if (cit) {
        return (
          <button
            key={idx}
            type="button"
            className={`ask-cit-pill${activeCid === cid ? ' is-active' : ''}`}
            title={`${cit.file_name}${cit.start_line ? `:${cit.start_line}` : cit.page_num ? ` 第 ${cit.page_num} 页` : ''} — ${cit.reason}`}
            onClick={() => onClickCitation(cit)}
          >
            [{cid}]
          </button>
        );
      }
    }
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return <strong key={idx}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
      return (
        <code key={idx} className="ask-inline-code">
          {part.slice(1, -1)}
        </code>
      );
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

function renderStructuredAnswer(
  markdown: string,
  citations: AskCitation[],
  activeCid: number | null,
  onClickCitation: (c: AskCitation) => void
): React.ReactNode {
  const lines = markdown.split('\n');
  const blocks: React.ReactNode[] = [];
  let listItems: string[] = [];

  const flushList = (keyPrefix: string) => {
    if (listItems.length === 0) return;
    blocks.push(
      <ul key={`${keyPrefix}-ul`} className="ask-md-list">
        {listItems.map((item, i) => (
          <li key={i}>
            {renderInlineWithCitations(item, citations, activeCid, onClickCitation)}
          </li>
        ))}
      </ul>
    );
    listItems = [];
  };

  lines.forEach((rawLine, idx) => {
    const line = rawLine.trim();
    if (!line) {
      flushList(`l-${idx}`);
      return;
    }
    if (line.startsWith('### ')) {
      flushList(`h-${idx}`);
      blocks.push(
        <h3 key={`h3-${idx}`} className="ask-md-h3">
          {line.slice(4)}
        </h3>
      );
      return;
    }
    if (line.startsWith('## ')) {
      flushList(`h2-${idx}`);
      blocks.push(
        <h2 key={`h2-${idx}`} className="ask-md-h2">
          {line.slice(3)}
        </h2>
      );
      return;
    }
    if (line.startsWith('- ') || line.startsWith('* ')) {
      listItems.push(line.slice(2));
      return;
    }
    flushList(`p-${idx}`);
    blocks.push(
      <p key={`p-${idx}`} className="ask-md-p">
        {renderInlineWithCitations(line, citations, activeCid, onClickCitation)}
      </p>
    );
  });
  flushList('end');
  return blocks;
}

export const AskStudioView: React.FC<AskStudioViewProps> = ({
  initialQuestion,
  onConsumeInitialQuestion,
  onJumpToSearchDoc,
  onDocMetaChanged,
}) => {
  const [question, setQuestion] = useState('');
  const [mode, setMode] = useState<'auto' | 'extractive'>('auto');
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [currentQuestion, setCurrentQuestion] = useState('');
  const [answerMd, setAnswerMd] = useState('');
  const [citations, setCitations] = useState<AskCitation[]>([]);
  const [usedMode, setUsedMode] = useState<string>('extractive');
  const [usedModel, setUsedModel] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const [history, setHistory] = useState<AskHistoryItem[]>([]);
  const [showHistory, setShowHistory] = useState(false);

  // Split right-hand citation preview state
  const [activeCid, setActiveCid] = useState<number | null>(null);
  const [previewDetail, setPreviewDetail] = useState<DocumentDetailResponse | null>(null);
  const [previewGraph, setPreviewGraph] = useState<GraphResponse | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewChunkId, setPreviewChunkId] = useState<number | null>(null);
  const [previewLine, setPreviewLine] = useState<number | null>(null);
  const [previewEndLine, setPreviewEndLine] = useState<number | null>(null);
  const [previewPage, setPreviewPage] = useState<number | null>(null);

  const streamAbortRef = useRef<AbortController | null>(null);
  const composingRef = useRef(false);

  const loadHistory = useCallback(async () => {
    try {
      const res = await api.listAskHistory(25);
      setHistory(res.history);
    } catch {
      // ignore transient error
    }
  }, []);

  useEffect(() => {
    void loadHistory();
  }, [loadHistory]);

  const inspectCitation = useCallback(
    async (cit: AskCitation, qText?: string) => {
      setActiveCid(cit.cid);
      setPreviewChunkId(cit.chunk_id);
      setPreviewLine(cit.start_line);
      setPreviewEndLine(cit.end_line);
      setPreviewPage(cit.page_num);
      setPreviewLoading(true);
      try {
        const [detail, graph] = await Promise.all([
          api.getDocument(cit.doc_id, qText ?? currentQuestion, { page: cit.page_num }),
          api.getGraph(cit.doc_id, 10),
        ]);
        setPreviewDetail(detail);
        setPreviewGraph(graph);
      } catch {
        // ignore
      } finally {
        setPreviewLoading(false);
      }
    },
    [currentQuestion]
  );

  const inspectDocById = useCallback(
    async (docId: number) => {
      setActiveCid(null);
      setPreviewChunkId(null);
      setPreviewLine(null);
      setPreviewEndLine(null);
      setPreviewPage(null);
      setPreviewLoading(true);
      try {
        const [detail, graph] = await Promise.all([
          api.getDocument(docId, currentQuestion),
          api.getGraph(docId, 10),
        ]);
        setPreviewDetail(detail);
        setPreviewGraph(graph);
      } finally {
        setPreviewLoading(false);
      }
    },
    [currentQuestion]
  );

  const runAsk = useCallback(
    async (rawQ: string) => {
      const q = rawQ.trim();
      if (!q) return;
      streamAbortRef.current?.abort();
      const ac = new AbortController();
      streamAbortRef.current = ac;

      setQuestion(q);
      setCurrentQuestion(q);
      setAsking(true);
      setError(null);
      setAnswerMd('');
      setCitations([]);
      setActiveCid(null);
      setShowHistory(false);

      let firstCitOpened = false;
      try {
        await api.askStream(
          { question: q, mode, max_citations: 8, save_history: true },
          {
            onCitations: (evt) => {
              setCitations(evt.citations);
              setUsedMode(evt.mode);
              setUsedModel(evt.model);
              if (!firstCitOpened && evt.citations.length > 0) {
                firstCitOpened = true;
                void inspectCitation(evt.citations[0], q);
              }
            },
            onDelta: (delta) => {
              setAnswerMd((prev) => prev + delta);
            },
            onDone: (evt) => {
              setAnswerMd(evt.answer_md);
              setCitations(evt.citations);
              setUsedMode(evt.mode);
              setUsedModel(evt.model);
              void loadHistory();
            },
          },
          ac.signal
        );
      } catch (err) {
        if ((err as Error).name !== 'AbortError') {
          setError(err instanceof Error ? err.message : '问答请求失败');
        }
      } finally {
        setAsking(false);
      }
    },
    [mode, inspectCitation, loadHistory]
  );

  useEffect(() => {
    if (initialQuestion && initialQuestion.trim()) {
      void runAsk(initialQuestion);
      onConsumeInitialQuestion?.();
    }
  }, [initialQuestion, runAsk, onConsumeInitialQuestion]);

  const handleCopyAnswer = async () => {
    if (!answerMd) return;
    try {
      await navigator.clipboard.writeText(answerMd);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore
    }
  };

  const handleLoadHistoryItem = (item: AskHistoryItem) => {
    setCurrentQuestion(item.question);
    setQuestion(item.question);
    setAnswerMd(item.answer_md);
    setCitations(item.citations);
    setUsedMode(item.mode);
    setUsedModel(item.model);
    setShowHistory(false);
    if (item.citations.length > 0) {
      void inspectCitation(item.citations[0], item.question);
    }
  };

  const handleDeleteHistory = async (e: React.MouseEvent, id: number) => {
    e.stopPropagation();
    await api.deleteAskHistory(id);
    setHistory((prev) => prev.filter((x) => x.id !== id));
  };

  return (
    <div className="ask-studio-shell">
      <section className="ask-left-pane" aria-label="跨模态溯源问答">
        <div className="ask-header">
          <div className="ask-header-title">
            <Sparkles size={16} />
            <div>
              <h2>问知识库 · 跨模态可溯源综合</h2>
              <p>综合代码、笔记、PDF、课件与截图，每条结论附带可一键验证的原文件定位引用</p>
            </div>
          </div>
          <button
            type="button"
            className={`btn-ghost${showHistory ? ' active' : ''}`}
            onClick={() => setShowHistory((v) => !v)}
          >
            <History size={14} />
            <span>历史 ({history.length})</span>
          </button>
        </div>

        <form
          className="ask-composer"
          onSubmit={(e) => {
            e.preventDefault();
            void runAsk(question);
          }}
        >
          <input
            type="text"
            className="ask-input"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onCompositionStart={() => {
              composingRef.current = true;
            }}
            onCompositionEnd={() => {
              composingRef.current = false;
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && (composingRef.current || e.nativeEvent.isComposing)) {
                e.preventDefault();
              }
            }}
            placeholder="向你的全部本地资料提问，例如：总结 KMP 越界报错原因与对应源码…"
          />
          <button type="submit" className="btn-primary ask-send-btn" disabled={asking || !question.trim()}>
            <Send size={14} />
            <span>{asking ? '综合中…' : '提问'}</span>
          </button>
        </form>

        <div className="ask-mode-row">
          <div className="scope-bar" role="group" aria-label="生成引擎模式">
            <button
              type="button"
              className={`filter-chip${mode === 'auto' ? ' active' : ''}`}
              onClick={() => setMode('auto')}
            >
              <Cpu size={12} />
              <span>智能模式（本机 Ollama 优先 / 自动降级）</span>
            </button>
            <button
              type="button"
              className={`filter-chip${mode === 'extractive' ? ' active' : ''}`}
              onClick={() => setMode('extractive')}
            >
              <BookOpen size={12} />
              <span>极速零依赖证据综合</span>
            </button>
          </div>
        </div>

        {showHistory ? (
          <div className="ask-history-panel">
            <div className="ask-section-label">本地问答历史（{history.length}）</div>
            {history.length === 0 ? (
              <p className="muted-copy">还没有历史记录，试试向本地知识库提第一个问题。</p>
            ) : (
              <ul className="ask-history-list">
                {history.map((item) => (
                  <li key={item.id}>
                    <button
                      type="button"
                      className="ask-history-btn"
                      onClick={() => handleLoadHistoryItem(item)}
                    >
                      <div className="ask-history-q">{item.question}</div>
                      <div className="ask-history-meta">
                        <span>
                          <Clock size={11} />{' '}
                          {new Date(item.created_at * 1000).toLocaleString('zh-CN')}
                        </span>
                        <span>{item.citations.length} 条证据</span>
                        <span
                          role="button"
                          tabIndex={0}
                          className="ask-history-del"
                          aria-label="删除该条记录"
                          onClick={(e) => void handleDeleteHistory(e, item.id)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') {
                              void handleDeleteHistory(e as unknown as React.MouseEvent, item.id);
                            }
                          }}
                        >
                          <Trash2 size={12} />
                        </span>
                      </div>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        ) : (
          <div className="ask-scroll-area">
            {error && <div className="error-box">{error}</div>}

            {!answerMd && !asking && (
              <div className="ask-welcome">
                <div className="ask-section-label">试试跨模态综合提问</div>
                <div className="ask-examples">
                  {ASK_EXAMPLES.map((ex) => (
                    <button
                      key={ex}
                      type="button"
                      className="sample-btn"
                      onClick={() => void runAsk(ex)}
                    >
                      <Sparkles size={13} className="sample-icon" />
                      <span>{ex}</span>
                      <ArrowRight size={13} className="sample-arrow" />
                    </button>
                  ))}
                </div>
              </div>
            )}

            {(answerMd || asking) && (
              <article className="ask-answer-card">
                <div className="ask-answer-top">
                  <div className="ask-answer-q">{currentQuestion}</div>
                  <div className="ask-answer-badges">
                    <span className="ask-mode-badge">
                      {usedMode === 'ollama' && usedModel
                        ? `本机 Ollama · ${usedModel}`
                        : '100% 离线证据综合'}
                    </span>
                    <button
                      type="button"
                      className="btn-ghost"
                      onClick={() => void handleCopyAnswer()}
                    >
                      {copied ? <Check size={13} /> : <Copy size={13} />}
                      <span>{copied ? '已复制' : '复制报告'}</span>
                    </button>
                  </div>
                </div>

                <div className="ask-answer-body">
                  {renderStructuredAnswer(answerMd, citations, activeCid, (cit) =>
                    void inspectCitation(cit)
                  )}
                  {asking && <span className="ask-cursor" aria-hidden="true" />}
                </div>
              </article>
            )}

            {citations.length > 0 && (
              <div className="ask-citations-section">
                <div className="ask-section-label">
                  证据链来源（{citations.length} 条 · 点击任意引用右侧立即定位原文件）
                </div>
                <ul className="ask-cit-list">
                  {citations.map((c) => {
                    const loc =
                      c.page_num != null
                        ? c.modality === 'office'
                          ? `幻灯片第 ${c.page_num} 页`
                          : `第 ${c.page_num} 页`
                        : c.start_line != null
                          ? `第 ${c.start_line} 行`
                          : null;
                    return (
                      <li key={c.cid}>
                        <button
                          type="button"
                          className={`ask-cit-card${activeCid === c.cid ? ' is-active' : ''}`}
                          onClick={() => void inspectCitation(c)}
                        >
                          <div className="ask-cit-head">
                            <span className="ask-cit-num">[{c.cid}]</span>
                            {c.modality === 'code' && <FileCode2 size={13} className="mod-icon mod-code" />}
                            {c.modality === 'markdown' && <FileText size={13} className="mod-icon mod-markdown" />}
                            {c.modality === 'pdf' && <FileText size={13} className="mod-icon mod-pdf" />}
                            {c.modality === 'office' && <Presentation size={13} className="mod-icon mod-office" />}
                            {c.modality === 'image' && <ImageIcon size={13} className="mod-icon mod-image" />}
                            <span className="ask-cit-file">{c.file_name}</span>
                            {loc && <span className="hit-loc">{loc}</span>}
                            <span className="ask-cit-reason">{c.reason}</span>
                          </div>
                          <p className="ask-cit-excerpt">{c.excerpt.slice(0, 160)}</p>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </div>
            )}
          </div>
        )}
      </section>

      <div className="ask-right-pane">
        {previewDetail && (
          <div className="ask-preview-topbar">
            <span>
              当前溯源预览：<strong>{previewDetail.document.file_name}</strong>
              {activeCid != null ? `（引用 [${activeCid}]）` : ''}
            </span>
            <button
              type="button"
              className="btn-ghost"
              onClick={() => onJumpToSearchDoc(previewDetail.document.id)}
            >
              <span>在搜索视图中打开</span>
              <ArrowRight size={13} />
            </button>
          </div>
        )}
        <PreviewPane
          detail={previewDetail}
          graph={previewGraph}
          query={currentQuestion}
          activeChunkId={previewChunkId}
          targetLine={previewLine}
          targetEndLine={previewEndLine}
          targetPage={previewPage}
          matchedLocations={[]}
          activeMatchIndex={0}
          loading={previewLoading}
          onSelectDoc={(docId) => void inspectDocById(docId)}
          onStepMatch={() => {}}
          onDocMetaChanged={() => {
            onDocMetaChanged?.();
            if (previewDetail) {
              void inspectDocById(previewDetail.document.id);
            }
          }}
        />
      </div>
    </div>
  );
};
