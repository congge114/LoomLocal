import React, { useCallback, useEffect, useId, useRef, useState } from 'react';
import {
  Clock,
  Command,
  FolderCog,
  Layers,
  Moon,
  Network,
  Pin,
  RefreshCw,
  Search,
  Sparkles,
  Star,
  Sun,
  Upload,
  X,
} from 'lucide-react';
import { api, hideNativeWindow, resolveAssetUrl } from './api';
import { AskStudioView } from './components/AskStudioView';
import { CommandPalette } from './components/CommandPalette';
import { GlobalGraphView } from './components/GlobalGraphView';
import { HighlightText } from './components/HighlightText';
import { InsightsView } from './components/InsightsView';
import { PreviewPane } from './components/PreviewPane';
import { RootsDialog } from './components/RootsDialog';
import type {
  DocumentDetailResponse,
  GraphResponse,
  HealthResponse,
  MatchedLocation,
  Modality,
  SearchByFileResponse,
  SearchHit,
  SearchResponse,
  TagCount,
  WatchedRoot,
} from './types';

const MODALITY_OPTIONS: { key: Modality | 'all'; label: string }[] = [
  { key: 'all', label: '全部' },
  { key: 'code', label: '代码' },
  { key: 'markdown', label: '笔记' },
  { key: 'pdf', label: 'PDF' },
  { key: 'office', label: '课件/文档' },
  { key: 'image', label: '截图' },
];

type TimePreset = 'all' | 'today' | '7d' | '30d';

const TIME_PRESETS: { key: TimePreset; label: string }[] = [
  { key: 'all', label: '全部时间' },
  { key: 'today', label: '今天' },
  { key: '7d', label: '近 7 天' },
  { key: '30d', label: '近 30 天' },
];

const SAMPLE_QUERIES = [
  '上个月 C++ 字符串匹配的报错截图',
  '讲特征值正交化的那页笔记',
  'Transformer 位置编码 PPT 课件',
  '系统架构图 流程图',
];

const RECENT_KEY = 'loom_recent_queries_v1';
const PINNED_KEY = 'loom_pinned_queries_v1';

function readStringList(key: string): string[] {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === 'string') : [];
  } catch {
    return [];
  }
}

function writeStringList(key: string, items: string[]): void {
  try {
    localStorage.setItem(key, JSON.stringify(items));
  } catch {
    // ignore storage quota errors
  }
}

function computeTimeBounds(preset: TimePreset): { time_from: number | null; time_to: number | null } {
  if (preset === 'all') return { time_from: null, time_to: null };
  const nowSec = Math.floor(Date.now() / 1000);
  if (preset === 'today') {
    const d = new Date();
    d.setHours(0, 0, 0, 0);
    return { time_from: Math.floor(d.getTime() / 1000), time_to: nowSec + 3600 };
  }
  const days = preset === '7d' ? 7 : 30;
  return { time_from: nowSec - days * 86400, time_to: nowSec + 3600 };
}

function formatRelativeDate(ts: number): string {
  const diffDays = Math.floor((Date.now() / 1000 - ts) / 86400);
  if (diffDays <= 0) return '今天';
  if (diffDays === 1) return '昨天';
  if (diffDays < 30) return `${diffDays} 天前`;
  return new Date(ts * 1000).toLocaleDateString('zh-CN');
}

export const App: React.FC = () => {
  const searchInputId = useId();
  const inputRef = useRef<HTMLInputElement | null>(null);
  const fileSearchInputRef = useRef<HTMLInputElement | null>(null);
  const composingRef = useRef(false);
  const searchAbortRef = useRef<AbortController | null>(null);
  const docAbortRef = useRef<AbortController | null>(null);
  const docReqSeqRef = useRef(0);

  const [viewMode, setViewMode] = useState<'search' | 'ask' | 'graph' | 'insights'>('search');
  const [cmdOpen, setCmdOpen] = useState(false);
  const [pendingAskQuestion, setPendingAskQuestion] = useState<string | null>(null);
  const [fileSearchInfo, setFileSearchInfo] = useState<SearchByFileResponse | null>(null);
  const [query, setQuery] = useState('');
  const [selectedModality, setSelectedModality] = useState<Modality | 'all'>('all');
  const [timePreset, setTimePreset] = useState<TimePreset>('all');
  const [starredOnly, setStarredOnly] = useState(false);
  const [selectedTag, setSelectedTag] = useState<string | null>(null);
  const [allTags, setAllTags] = useState<TagCount[]>([]);
  const [useInferredFilters, setUseInferredFilters] = useState(true);

  const [recentQueries, setRecentQueries] = useState<string[]>(() => readStringList(RECENT_KEY));
  const [pinnedQueries, setPinnedQueries] = useState<string[]>(() => readStringList(PINNED_KEY));

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [roots, setRoots] = useState<WatchedRoot[]>([]);
  const [rootsModalOpen, setRootsModalOpen] = useState(false);

  const [searching, setSearching] = useState(false);
  const [searchData, setSearchData] = useState<SearchResponse | null>(null);
  const [searchErr, setSearchErr] = useState<string | null>(null);

  const [activeDocId, setActiveDocId] = useState<number | null>(null);
  const [activeChunkId, setActiveChunkId] = useState<number | null>(null);
  const [targetLine, setTargetLine] = useState<number | null>(null);
  const [targetEndLine, setTargetEndLine] = useState<number | null>(null);
  const [targetPage, setTargetPage] = useState<number | null>(null);
  const [matchedLocations, setMatchedLocations] = useState<MatchedLocation[]>([]);
  const [activeMatchIndex, setActiveMatchIndex] = useState(0);

  const [docDetail, setDocDetail] = useState<DocumentDetailResponse | null>(null);
  const [docGraph, setDocGraph] = useState<GraphResponse | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);

  const [scanBanner, setScanBanner] = useState<string | null>(null);
  const [railWidth, setRailWidth] = useState<number>(380);
  const [draggingDivider, setDraggingDivider] = useState(false);

  // Two-state system-aware color-scheme toggle (modern-web-guidance: dark-mode-toggle)
  const getSystemTheme = (): 'light' | 'dark' =>
    window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';

  const getStoredScheme = (): 'light' | 'dark' | null => {
    try {
      const v = localStorage.getItem('color-scheme');
      return v === 'light' || v === 'dark' ? v : null;
    } catch {
      return null;
    }
  };

  const [resolvedTheme, setResolvedTheme] = useState<'light' | 'dark'>(
    () => getStoredScheme() ?? getSystemTheme()
  );

  useEffect(() => {
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const sync = () => {
      const stored = getStoredScheme();
      const meta = document.querySelector('meta[name="color-scheme"]');
      if (meta) meta.setAttribute('content', stored ?? 'light dark');
      setResolvedTheme(stored ?? (mq.matches ? 'dark' : 'light'));
    };
    mq.addEventListener('change', sync);
    window.addEventListener('storage', sync);
    return () => {
      mq.removeEventListener('change', sync);
      window.removeEventListener('storage', sync);
    };
  }, []);

  const handleToggleTheme = () => {
    const sys = getSystemTheme();
    const target: 'light' | 'dark' = resolvedTheme === 'dark' ? 'light' : 'dark';
    const meta = document.querySelector('meta[name="color-scheme"]');
    try {
      if (target === sys) {
        localStorage.removeItem('color-scheme');
        if (meta) meta.setAttribute('content', 'light dark');
      } else {
        localStorage.setItem('color-scheme', target);
        if (meta) meta.setAttribute('content', target);
      }
    } catch {
      if (meta) meta.setAttribute('content', target);
    }
    setResolvedTheme(target);
  };

  const handleDividerPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDraggingDivider(true);
    const startX = e.clientX;
    const startW = railWidth;
    const onMove = (mv: PointerEvent) => {
      const next = Math.min(540, Math.max(280, startW + (mv.clientX - startX)));
      setRailWidth(next);
    };
    const onUp = () => {
      setDraggingDivider(false);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
  };

  const recordRecentQuery = useCallback((q: string) => {
    const trimmed = q.trim();
    if (trimmed.length < 2) return;
    setRecentQueries((prev) => {
      const next = [trimmed, ...prev.filter((item) => item !== trimmed)].slice(0, 8);
      writeStringList(RECENT_KEY, next);
      return next;
    });
  }, []);

  const togglePinQuery = (q: string) => {
    setPinnedQueries((prev) => {
      const exists = prev.includes(q);
      const next = exists ? prev.filter((item) => item !== q) : [q, ...prev].slice(0, 8);
      writeStringList(PINNED_KEY, next);
      return next;
    });
  };

  const refreshMeta = useCallback(async () => {
    try {
      const [h, r, t] = await Promise.all([api.health(), api.listRoots(), api.listTags()]);
      setHealth(h);
      setRoots(r.roots);
      setAllTags(t.tags);
    } catch {
      // backend might still be booting
    }
  }, []);

  // Expose search-focus & native folder drag-drop hooks for macOS LoomLocal.app
  useEffect(() => {
    window.__LOOM_FOCUS_SEARCH__ = () => {
      inputRef.current?.focus();
      inputRef.current?.select();
    };
    window.__LOOM_ON_DROP_FOLDER__ = (absPath: string) => {
      if (!absPath) return;
      setScanBanner(`已拖入文件夹，正在整理资料…`);
      void api
        .addRoot(absPath, true)
        .then(() => refreshMeta())
        .catch((err) => {
          setSearchErr(err instanceof Error ? err.message : '添加拖入文件夹失败');
          setScanBanner(null);
        });
    };
    return () => {
      delete window.__LOOM_FOCUS_SEARCH__;
      delete window.__LOOM_ON_DROP_FOLDER__;
    };
  }, [refreshMeta]);

  useEffect(() => {
    void refreshMeta();
    const unsub = api.subscribeEvents((evt) => {
      const type = String(evt.type ?? '');
      if (type === 'scan_progress') {
        setScanBanner(
          `正在整理资料：${evt.processed} / ${evt.total} · ${String(evt.current_file ?? '')}`
        );
      } else if (type === 'scan_completed') {
        setScanBanner(`资料已更新：新增或变更 ${evt.indexed} 份`);
        void refreshMeta();
        setTimeout(() => setScanBanner(null), 4000);
      } else if (type === 'file_indexed' || type === 'file_deleted') {
        void refreshMeta();
      }
    });
    return unsub;
  }, [refreshMeta]);

  // Race-free decoupled document & graph loading (AbortController + monotonic seq ID)
  const loadDocumentContext = useCallback(
    async (
      docId: number,
      opts?: {
        chunkId?: number | null;
        startLine?: number | null;
        endLine?: number | null;
        pageNum?: number | null;
        locations?: MatchedLocation[];
        matchIdx?: number;
        q?: string;
      }
    ) => {
      docAbortRef.current?.abort();
      const ac = new AbortController();
      docAbortRef.current = ac;
      const reqSeq = ++docReqSeqRef.current;

      setActiveDocId(docId);
      setActiveChunkId(opts?.chunkId ?? null);
      setTargetLine(opts?.startLine ?? null);
      setTargetEndLine(opts?.endLine ?? null);
      setTargetPage(opts?.pageNum ?? null);
      if (opts?.locations !== undefined) {
        setMatchedLocations(opts.locations);
        setActiveMatchIndex(opts.matchIdx ?? 0);
      }
      setLoadingDetail(true);

      // Load document preview FIRST (with lazy page hint for PDFs); graph loads independently
      const docPromise = api
        .getDocument(docId, opts?.q ?? query, {
          page: opts?.pageNum ?? null,
          signal: ac.signal,
        })
        .then((detail) => {
          if (reqSeq !== docReqSeqRef.current) return;
          setDocDetail(detail);
          setLoadingDetail(false);
        })
        .catch(() => {
          if (reqSeq === docReqSeqRef.current) setLoadingDetail(false);
        });

      const graphPromise = api
        .getGraph(docId, 10, ac.signal)
        .then((graph) => {
          if (reqSeq !== docReqSeqRef.current) return;
          setDocGraph(graph);
        })
        .catch(() => {
          // ignore abort
        });

      await Promise.allSettled([docPromise, graphPromise]);
    },
    [query]
  );

  const runFileReverseSearch = useCallback(
    async (file: File) => {
      setSearching(true);
      setSearchErr(null);
      setViewMode('search');
      try {
        const buf = await file.arrayBuffer();
        const bytes = new Uint8Array(buf);
        let binary = '';
        const chunkSize = 0x8000;
        for (let i = 0; i < bytes.length; i += chunkSize) {
          binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
        }
        const b64 = btoa(binary);
        const res = await api.searchByFile({
          filename: file.name,
          content_base64: b64,
          limit: 15,
        });
        setFileSearchInfo(res);
        setSearchData({
          query: `以文件搜相似：${res.source_file}`,
          terms: res.terms,
          vec_mode: 'file-reverse-search',
          parsed_intent: {
            modalities: [],
            time_from: null,
            time_to: null,
            time_label: null,
            relaxed: false,
          },
          results: res.results,
        });
        if (res.results.length > 0) {
          const first = res.results[0];
          void loadDocumentContext(first.doc_id, {
            chunkId: first.chunk_id,
            startLine: first.start_line,
            endLine: first.end_line,
            pageNum: first.page_num,
            locations: first.matched_locations ?? [],
            matchIdx: 0,
            q: res.terms.slice(0, 6).join(' '),
          });
        }
      } catch (err) {
        setSearchErr(err instanceof Error ? err.message : '以文件反向检索失败');
      } finally {
        setSearching(false);
      }
    },
    [loadDocumentContext]
  );

  const runSearch = useCallback(
    async (
      qText: string,
      opts?: {
        modality?: Modality | 'all';
        preset?: TimePreset;
        tag?: string | null;
        starred?: boolean;
        inferred?: boolean;
        saveHistory?: boolean;
      }
    ) => {
      const trimmed = qText.trim();
      if (!trimmed) {
        searchAbortRef.current?.abort();
        setFileSearchInfo(null);
        setSearchData(null);
        setSearchErr(null);
        setSearching(false);
        return;
      }
      setFileSearchInfo(null);

      searchAbortRef.current?.abort();
      const ac = new AbortController();
      searchAbortRef.current = ac;

      const mod = opts?.modality ?? selectedModality;
      const preset = opts?.preset ?? timePreset;
      const effTag = opts?.tag !== undefined ? opts.tag : selectedTag;
      const effStarred = opts?.starred !== undefined ? opts.starred : starredOnly;
      const inferred = opts?.inferred ?? useInferredFilters;
      const { time_from, time_to } = computeTimeBounds(preset);

      setSearching(true);
      setSearchErr(null);
      try {
        const res = await api.search(
          {
            query: trimmed,
            modalities: mod === 'all' ? null : [mod],
            time_from,
            time_to,
            tag: effTag,
            starred_only: effStarred,
            apply_inferred_filters: inferred && preset === 'all',
            limit: 20,
          },
          ac.signal
        );
        if (ac.signal.aborted) return;
        setSearchData(res);
        if (opts?.saveHistory) {
          recordRecentQuery(trimmed);
        }
        if (res.results.length > 0) {
          const first = res.results[0];
          void loadDocumentContext(first.doc_id, {
            chunkId: first.chunk_id,
            startLine: first.start_line,
            endLine: first.end_line,
            pageNum: first.page_num,
            locations: first.matched_locations ?? [],
            matchIdx: 0,
            q: trimmed,
          });
        } else {
          setActiveDocId(null);
          setDocDetail(null);
          setDocGraph(null);
          setMatchedLocations([]);
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setSearchErr(err instanceof Error ? err.message : '检索失败，请检查本地引擎是否运行');
      } finally {
        if (!ac.signal.aborted) setSearching(false);
      }
    },
    [
      selectedModality,
      timePreset,
      selectedTag,
      starredOnly,
      useInferredFilters,
      loadDocumentContext,
      recordRecentQuery,
    ]
  );

  // Debounced live search-as-you-type (180ms, skipped while IME composing)
  useEffect(() => {
    if (composingRef.current) return;
    const trimmed = query.trim();
    if (!trimmed) {
      searchAbortRef.current?.abort();
      setSearchData(null);
      setSearchErr(null);
      return;
    }
    const timer = window.setTimeout(() => {
      void runSearch(trimmed, { saveHistory: false });
    }, 180);
    return () => window.clearTimeout(timer);
  }, [query, runSearch]);

  // Global Cmd/Ctrl+K command palette, ↑/↓ result navigation, Enter open active, Esc clear/hide
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCmdOpen((v) => !v);
        return;
      }

      if (rootsModalOpen || cmdOpen) return;

      if (e.key === 'Escape') {
        if (query.trim()) {
          e.preventDefault();
          setQuery('');
          inputRef.current?.focus();
        } else {
          hideNativeWindow();
        }
        return;
      }

      if (
        (e.key === 'ArrowDown' || e.key === 'ArrowUp') &&
        searchData &&
        searchData.results.length > 0 &&
        document.activeElement?.tagName !== 'TEXTAREA'
      ) {
        const list = searchData.results;
        const curIdx = list.findIndex((h) => h.doc_id === activeDocId);
        const nextIdx =
          e.key === 'ArrowDown'
            ? (curIdx + 1) % list.length
            : (curIdx - 1 + list.length) % list.length;
        e.preventDefault();
        const nextHit = list[nextIdx];
        void loadDocumentContext(nextHit.doc_id, {
          chunkId: nextHit.chunk_id,
          startLine: nextHit.start_line,
          endLine: nextHit.end_line,
          pageNum: nextHit.page_num,
          locations: nextHit.matched_locations ?? [],
          matchIdx: 0,
          q: searchData.query,
        });
        return;
      }

      if (
        e.key === 'Enter' &&
        docDetail &&
        document.activeElement?.tagName !== 'INPUT' &&
        document.activeElement?.tagName !== 'BUTTON' &&
        document.activeElement?.tagName !== 'TEXTAREA'
      ) {
        e.preventDefault();
        void api.openLocalFile(docDetail.document.abs_path, {
          line: targetLine,
          page: docDetail.document.modality === 'pdf' ? targetPage : null,
        });
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    searchData,
    activeDocId,
    rootsModalOpen,
    cmdOpen,
    query,
    docDetail,
    targetLine,
    targetPage,
    loadDocumentContext,
  ]);

  const handleSelectHit = (hit: SearchHit) => {
    void loadDocumentContext(hit.doc_id, {
      chunkId: hit.chunk_id,
      startLine: hit.start_line,
      endLine: hit.end_line,
      pageNum: hit.page_num,
      locations: hit.matched_locations ?? [],
      matchIdx: 0,
      q: searchData?.query ?? query,
    });
  };

  const handleStepMatch = (nextIdx: number) => {
    const loc = matchedLocations[nextIdx];
    if (!loc || activeDocId == null) return;
    setActiveMatchIndex(nextIdx);
    setActiveChunkId(loc.chunk_id);
    setTargetLine(loc.start_line);
    setTargetEndLine(loc.end_line);
    setTargetPage(loc.page_num);
  };

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setUseInferredFilters(true);
    void runSearch(query, { inferred: true, saveHistory: true });
  };

  // IME-safe Enter handling per modern-web-guidance (isComposing || keyCode === 229)
  const handleInputKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter') {
      if (e.nativeEvent.isComposing || e.keyCode === 229) {
        return;
      }
    }
  };

  const triggerQueryShortcut = (q: string) => {
    setQuery(q);
    setSelectedModality('all');
    setTimePreset('all');
    setUseInferredFilters(true);
    void runSearch(q, { modality: 'all', preset: 'all', inferred: true, saveHistory: true });
  };

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="top-row">
          <div className="brand-block">
            <span className="status-dot" title={health ? '本地引擎在线' : '连接引擎中'} />
            <span className="brand-name">LoomLocal</span>
            <div className="view-switch" role="tablist" aria-label="视图切换">
              <button
                type="button"
                role="tab"
                aria-selected={viewMode === 'search'}
                className={`view-switch-btn${viewMode === 'search' ? ' active' : ''}`}
                onClick={() => setViewMode('search')}
              >
                <Search size={13} />
                <span>搜索</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={viewMode === 'ask'}
                className={`view-switch-btn${viewMode === 'ask' ? ' active' : ''}`}
                onClick={() => setViewMode('ask')}
              >
                <Sparkles size={13} />
                <span>问知识库</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={viewMode === 'graph'}
                className={`view-switch-btn${viewMode === 'graph' ? ' active' : ''}`}
                onClick={() => setViewMode('graph')}
              >
                <Network size={13} />
                <span>知识图谱</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={viewMode === 'insights'}
                className={`view-switch-btn${viewMode === 'insights' ? ' active' : ''}`}
                onClick={() => setViewMode('insights')}
              >
                <Layers size={13} />
                <span>洞察</span>
              </button>
            </div>
            {health && (
              <span className="brand-stats">
                {health.stats.total_documents} 份资料 · {health.stats.total_edges} 条关联
              </span>
            )}
          </div>

          <input
            ref={fileSearchInputRef}
            type="file"
            className="sr-only"
            aria-label="选择本地图片或文件反向搜索相似内容"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) {
                void runFileReverseSearch(file);
                e.target.value = '';
              }
            }}
          />

          <form className="search-form" onSubmit={handleSearchSubmit}>
            <div className="search-capsule">
              <label htmlFor={searchInputId} className="sr-only">
                描述内容搜索本地资料
              </label>
              <Search size={16} className="search-icon" aria-hidden="true" />
              <input
                ref={inputRef}
                id={searchInputId}
                type="search"
                className="search-input"
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  if (viewMode !== 'search') setViewMode('search');
                }}
                onCompositionStart={() => {
                  composingRef.current = true;
                }}
                onCompositionEnd={(e) => {
                  composingRef.current = false;
                  setQuery(e.currentTarget.value);
                }}
                onKeyDown={handleInputKeyDown}
                placeholder="描述你想找的内容，如“上个月 C++ 字符串匹配的报错截图”…（⌘K 命令面板）"
              />
              {query ? (
                <button
                  type="button"
                  className="search-clear-btn"
                  aria-label="清空搜索词"
                  onClick={() => {
                    setQuery('');
                    setFileSearchInfo(null);
                    inputRef.current?.focus();
                  }}
                >
                  <X size={13} />
                </button>
              ) : (
                <button
                  type="button"
                  className="search-kbd-btn"
                  title="打开全局命令面板 (⌘K)"
                  onClick={() => setCmdOpen(true)}
                >
                  <Command size={11} />K
                </button>
              )}
            </div>
            <button
              type="button"
              className="btn-secondary file-search-btn"
              title="上传任意图片、代码或文档反向搜索相似本地资料（不入库）"
              onClick={() => fileSearchInputRef.current?.click()}
            >
              <Upload size={14} />
              <span>以图/文件搜</span>
            </button>
            <button
              type="submit"
              className={`btn-primary search-submit${searching ? ' is-busy' : ''}`}
              disabled={searching || !query.trim()}
            >
              {searching ? <RefreshCw size={14} className="spin" /> : null}
              <span>{searching ? '检索中' : '检索'}</span>
            </button>
          </form>

          <div className="top-actions">
            <button
              type="button"
              className="btn-secondary theme-toggle-btn"
              onClick={handleToggleTheme}
              title={resolvedTheme === 'dark' ? '切换至浅色纸白模式' : '切换至深色石墨模式'}
              aria-label={resolvedTheme === 'dark' ? '切换至浅色模式' : '切换至深色模式'}
            >
              {resolvedTheme === 'dark' ? (
                <Sun size={15} className="theme-icon" />
              ) : (
                <Moon size={15} className="theme-icon" />
              )}
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => setRootsModalOpen(true)}
            >
              <FolderCog size={15} className="btn-icon-nudge" />
              <span>搜索范围</span>
              <span className="count-badge">{roots.length}</span>
            </button>
          </div>
        </div>

          {viewMode === 'search' && (
          <div className="filter-row">
            <div className="scope-bar" role="group" aria-label="按文件类型过滤">
              {MODALITY_OPTIONS.map((opt) => {
                const active = selectedModality === opt.key;
                return (
                  <button
                    key={opt.key}
                    type="button"
                    className={`filter-chip${active ? ' active' : ''}`}
                    aria-pressed={active}
                    onClick={() => {
                      setSelectedModality(opt.key);
                      if (query.trim()) {
                        void runSearch(query, { modality: opt.key });
                      }
                    }}
                  >
                    {opt.key !== 'all' && <span className={`mod-dot mod-${opt.key}`} />}
                    <span>{opt.label}</span>
                  </button>
                );
              })}
            </div>

            <div className="scope-bar time-scope-bar" role="group" aria-label="按时间范围过滤">
              <Clock size={12} className="time-scope-icon" aria-hidden="true" />
              {TIME_PRESETS.map((tp) => {
                const active = timePreset === tp.key;
                return (
                  <button
                    key={tp.key}
                    type="button"
                    className={`filter-chip${active ? ' active' : ''}`}
                    aria-pressed={active}
                    onClick={() => {
                      setTimePreset(tp.key);
                      if (query.trim()) {
                        void runSearch(query, { preset: tp.key });
                      }
                    }}
                  >
                    <span>{tp.label}</span>
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              className={`filter-chip star-filter-chip${starredOnly ? ' active' : ''}`}
              aria-pressed={starredOnly}
              onClick={() => {
                const next = !starredOnly;
                setStarredOnly(next);
                if (query.trim()) {
                  void runSearch(query, { starred: next });
                }
              }}
            >
              <Star size={12} fill={starredOnly ? 'currentColor' : 'none'} />
              <span>收藏</span>
            </button>

            {allTags.slice(0, 6).map((t) => {
              const active = selectedTag === t.tag;
              return (
                <button
                  key={t.tag}
                  type="button"
                  className={`filter-chip tag-filter-chip${active ? ' active' : ''}`}
                  aria-pressed={active}
                  onClick={() => {
                    const next = active ? null : t.tag;
                    setSelectedTag(next);
                    if (query.trim()) {
                      void runSearch(query, { tag: next });
                    }
                  }}
                >
                  <span>#{t.tag}</span>
                </button>
              );
            })}

            {timePreset === 'all' && searchData?.parsed_intent.time_label && useInferredFilters && (
              <div className="inferred-chip">
                <Sparkles size={13} />
                <span>
                  时间意图：{searchData.parsed_intent.time_label}
                  {searchData.parsed_intent.relaxed ? '（已自动放宽）' : ''}
                </span>
                <button
                  type="button"
                  className="chip-clear"
                  aria-label="取消自动时间过滤"
                  onClick={() => {
                    setUseInferredFilters(false);
                    void runSearch(searchData.query, { inferred: false });
                  }}
                >
                  <X size={12} />
                </button>
              </div>
            )}

            {scanBanner && (
              <div className="scan-pill" role="status">
                <RefreshCw size={12} className="spin" />
                <span>{scanBanner}</span>
              </div>
            )}
          </div>
          )}
      </header>

      {viewMode === 'ask' ? (
        <AskStudioView
          initialQuestion={pendingAskQuestion}
          onConsumeInitialQuestion={() => setPendingAskQuestion(null)}
          onJumpToSearchDoc={(docId) => {
            setViewMode('search');
            void loadDocumentContext(docId, { locations: [], matchIdx: 0 });
          }}
          onDocMetaChanged={() => void refreshMeta()}
        />
      ) : viewMode === 'graph' ? (
        <GlobalGraphView
          tags={allTags}
          onOpenDocumentInSearch={(docId) => {
            setViewMode('search');
            void loadDocumentContext(docId, { locations: [], matchIdx: 0 });
          }}
        />
      ) : viewMode === 'insights' ? (
        <InsightsView
          onOpenDocument={(docId) => {
            setViewMode('search');
            void loadDocumentContext(docId, { locations: [], matchIdx: 0 });
          }}
          onOpenInGraph={() => setViewMode('graph')}
          onAskTopic={(q) => {
            setPendingAskQuestion(q);
            setViewMode('ask');
          }}
        />
      ) : (
      <main
        className={`workspace-grid${draggingDivider ? ' is-resizing' : ''}`}
        style={{ '--rail-width': `${railWidth}px` } as React.CSSProperties}
      >
        <aside
          className="results-rail"
          aria-label="检索结果列表"
          onDragOver={(e) => {
            if (e.dataTransfer.types.includes('Files')) e.preventDefault();
          }}
          onDrop={(e) => {
            const file = e.dataTransfer.files?.[0];
            if (file) {
              e.preventDefault();
              void runFileReverseSearch(file);
            }
          }}
        >
          {searchErr && <div className="error-banner">{searchErr}</div>}

          {fileSearchInfo && (
            <div className="file-reverse-banner">
              <div className="file-reverse-head">
                <Upload size={13} />
                <strong>以文件反向检索：{fileSearchInfo.source_file}</strong>
                <button
                  type="button"
                  className="icon-btn"
                  aria-label="清除文件反向检索"
                  onClick={() => {
                    setFileSearchInfo(null);
                    setSearchData(null);
                  }}
                >
                  <X size={12} />
                </button>
              </div>
              <p className="file-reverse-preview">{fileSearchInfo.extracted_preview.slice(0, 140)}</p>
            </div>
          )}

          {!searchData ? (
            <div className="rail-welcome">
              {pinnedQueries.length > 0 && (
                <div className="history-section">
                  <div className="history-head">
                    <span>固定常用查询</span>
                  </div>
                  <div className="sample-list">
                    {pinnedQueries.map((pq) => (
                      <div key={pq} className="history-row">
                        <button
                          type="button"
                          className="sample-btn history-btn"
                          onClick={() => triggerQueryShortcut(pq)}
                        >
                          {pq}
                        </button>
                        <button
                          type="button"
                          className="icon-btn pin-btn is-pinned"
                          title="取消固定"
                          aria-label="取消固定查询"
                          onClick={() => togglePinQuery(pq)}
                        >
                          <Pin size={13} />
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {recentQueries.length > 0 && (
                <div className="history-section">
                  <div className="history-head">
                    <span>最近搜索</span>
                    <button
                      type="button"
                      className="btn-ghost clear-hist-btn"
                      onClick={() => {
                        setRecentQueries([]);
                        writeStringList(RECENT_KEY, []);
                      }}
                    >
                      清空
                    </button>
                  </div>
                  <div className="sample-list">
                    {recentQueries.map((rq) => {
                      const pinned = pinnedQueries.includes(rq);
                      return (
                        <div key={rq} className="history-row">
                          <button
                            type="button"
                            className="sample-btn history-btn"
                            onClick={() => triggerQueryShortcut(rq)}
                          >
                            {rq}
                          </button>
                          <button
                            type="button"
                            className={`icon-btn pin-btn${pinned ? ' is-pinned' : ''}`}
                            title={pinned ? '取消固定' : '固定为常用查询'}
                            aria-label={pinned ? '取消固定' : '固定为常用查询'}
                            onClick={() => togglePinQuery(rq)}
                          >
                            <Pin size={13} />
                          </button>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              <p className="welcome-heading">记不住文件名？直接描述内容来找</p>
              <p className="welcome-sub">
                支持搜索代码、笔记、PDF 和截图里的文字。全部在本机完成，文件绝不上传云端。
              </p>
              {roots.length === 0 && (
                <button
                  type="button"
                  className="btn-primary welcome-cta"
                  onClick={() => setRootsModalOpen(true)}
                >
                  选择要搜索的文件夹
                </button>
              )}
              <div className="sample-heading">点一下试试看</div>
              <div className="sample-list">
                {SAMPLE_QUERIES.map((sq) => (
                  <button
                    key={sq}
                    type="button"
                    className="sample-btn"
                    onClick={() => triggerQueryShortcut(sq)}
                  >
                    {sq}
                  </button>
                ))}
              </div>
              <p className="welcome-kbd-hint">
                快捷键：⌥Space 随时呼出 · ↑↓ 切换 · Enter 打开原文件
              </p>
            </div>
          ) : searchData.results.length === 0 ? (
            <div className="rail-empty">
              <p>没找到匹配的内容</p>
              <span>可以换个说法试试，或在右上角「搜索范围」确认目标文件夹已添加。</span>
            </div>
          ) : (
            <>
              <div className="rail-meta">
                <span>找到 {searchData.results.length} 份相关资料</span>
                {query.trim() && !fileSearchInfo && (
                  <button
                    type="button"
                    className="btn-ghost rail-ask-btn"
                    onClick={() => {
                      setPendingAskQuestion(query.trim());
                      setViewMode('ask');
                    }}
                  >
                    <Sparkles size={12} />
                    <span>问知识库</span>
                  </button>
                )}
              </div>
              <ul className="hit-list">
                {searchData.results.map((hit, idx) => {
                  const selected = hit.doc_id === activeDocId;
                  return (
                    <li
                      key={`${hit.doc_id}-${hit.chunk_id}`}
                      className="hit-row-enter"
                      style={{ '--stagger': idx } as React.CSSProperties}
                    >
                      <button
                        type="button"
                        className={`hit-item${selected ? ' selected' : ''}`}
                        onClick={() => handleSelectHit(hit)}
                      >
                        <div className="hit-top">
                          <span className={`mod-dot mod-${hit.modality}`} />
                          <span className="hit-title">{hit.title}</span>
                          {hit.matched_chunks > 1 && (
                            <span className="hit-multi-badge">{hit.matched_chunks} 处</span>
                          )}
                          {hit.page_num != null && <span className="hit-loc">P.{hit.page_num}</span>}
                          {hit.start_line != null && (
                            <span className="hit-loc">L{hit.start_line}</span>
                          )}
                        </div>

                        <div className="hit-body">
                          <p className="hit-snippet">
                            <HighlightText text={hit.snippet} spans={hit.highlight_spans} />
                          </p>
                          {hit.thumb_url && hit.modality === 'image' && (
                            <img
                              src={resolveAssetUrl(hit.thumb_url)}
                              alt={hit.file_name}
                              className="hit-thumb"
                              loading="lazy"
                            />
                          )}
                        </div>

                        <div className="hit-foot">
                          <span className="hit-path">{hit.rel_path}</span>
                          <span className="hit-date">{formatRelativeDate(hit.modified_at)}</span>
                        </div>
                        {hit.related_preview.length > 0 && (
                          <div className="hit-links-hint">
                            关联：{hit.related_preview.map((n) => n.file_name).join('、')}
                          </div>
                        )}
                      </button>
                    </li>
                  );
                })}
              </ul>
            </>
          )}
        </aside>

        <div
          className="split-divider"
          role="separator"
          aria-orientation="vertical"
          aria-label="拖拽调整结果栏宽度（双击重置）"
          title="拖拽调整宽度，双击重置"
          onPointerDown={handleDividerPointerDown}
          onDoubleClick={() => setRailWidth(380)}
        />

        <PreviewPane
          detail={docDetail}
          graph={docGraph}
          query={searchData?.query ?? query}
          activeChunkId={activeChunkId}
          targetLine={targetLine}
          targetEndLine={targetEndLine}
          targetPage={targetPage}
          matchedLocations={matchedLocations}
          activeMatchIndex={activeMatchIndex}
          loading={loadingDetail}
          onSelectDoc={(docId) =>
            void loadDocumentContext(docId, { locations: [], matchIdx: 0 })
          }
          onStepMatch={handleStepMatch}
          onDocMetaChanged={() => {
            void refreshMeta();
            if (activeDocId != null) {
              void loadDocumentContext(activeDocId, {
                chunkId: activeChunkId,
                startLine: targetLine,
                endLine: targetEndLine,
                pageNum: targetPage,
                locations: matchedLocations,
                matchIdx: activeMatchIndex,
                q: searchData?.query ?? query,
              });
            }
          }}
        />
      </main>
      )}

      <CommandPalette
        open={cmdOpen}
        resolvedTheme={resolvedTheme}
        onClose={() => setCmdOpen(false)}
        onSwitchView={(v) => setViewMode(v)}
        onAskQuestion={(q) => {
          setPendingAskQuestion(q);
          setViewMode('ask');
        }}
        onOpenDocument={(docId) => {
          setViewMode('search');
          void loadDocumentContext(docId, { locations: [], matchIdx: 0 });
        }}
        onToggleTheme={handleToggleTheme}
        onOpenSettings={() => setRootsModalOpen(true)}
        onRescan={() => {
          void api.triggerIndex(undefined, false);
          setScanBanner('正在重新扫描文件夹…');
        }}
        onTriggerFileSearch={() => fileSearchInputRef.current?.click()}
      />

      <RootsDialog
        open={rootsModalOpen}
        roots={roots}
        health={health}
        onClose={() => setRootsModalOpen(false)}
        onAddRoot={async (absPath) => {
          await api.addRoot(absPath, true);
          await refreshMeta();
        }}
        onDeleteRoot={async (rootId) => {
          await api.deleteRoot(rootId);
          await refreshMeta();
        }}
        onRescan={async (rootId) => {
          await api.triggerIndex(rootId, false);
          setScanBanner('正在重新扫描文件夹…');
        }}
        onModelSwitched={async () => {
          await refreshMeta();
          setScanBanner('已切换本地模型，正在后台重新整理资料…');
        }}
      />
    </div>
  );
};
