import type {
  AskCitation,
  AskHistoryItem,
  AskResponse,
  CollectionDetail,
  CollectionSummary,
  DiagnosticsResponse,
  DocumentChunk,
  DocumentDetailResponse,
  DocumentListItem,
  GlobalGraphResponse,
  GraphPathResponse,
  GraphResponse,
  HealthResponse,
  InsightsResponse,
  Modality,
  SearchByFileResponse,
  SearchResponse,
  SimilarDocsResponse,
  TagCount,
  TimelineResponse,
  TopicCluster,
  WatchedRoot,
} from './types';

declare global {
  interface Window {
    __LOCAL_KG_CONFIG__?: {
      baseUrl?: string;
      token?: string;
    };
    __LOOM_NATIVE__?: {
      pickDirectory: () => Promise<string | null>;
      hideWindow?: () => void;
    };
    __LOOM_FOCUS_SEARCH__?: () => void;
    __LOOM_ON_DROP_FOLDER__?: (absPath: string) => void;
    __TAURI_INTERNALS__?: unknown;
  }
}

export function hasNativeDirectoryPicker(): boolean {
  return typeof window.__LOOM_NATIVE__?.pickDirectory === 'function';
}

export async function pickNativeDirectory(): Promise<string | null> {
  if (!window.__LOOM_NATIVE__?.pickDirectory) return null;
  return await window.__LOOM_NATIVE__.pickDirectory();
}

export function hideNativeWindow(): boolean {
  if (typeof window.__LOOM_NATIVE__?.hideWindow === 'function') {
    window.__LOOM_NATIVE__.hideWindow();
    return true;
  }
  return false;
}

function getBaseUrl(): string {
  return window.__LOCAL_KG_CONFIG__?.baseUrl?.replace(/\/$/, '') ?? '';
}

function getToken(): string {
  return window.__LOCAL_KG_CONFIG__?.token ?? '';
}

function authHeaders(): Record<string, string> {
  const token = getToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export function resolveAssetUrl(path: string | null | undefined): string {
  if (!path) return '';
  const base = getBaseUrl();
  const token = getToken();
  const full = `${base}${path}`;
  if (!token) return full;
  const sep = full.includes('?') ? '&' : '?';
  return `${full}${sep}token=${encodeURIComponent(token)}`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${getBaseUrl()}${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...authHeaders(),
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    const detail = await res.text().catch(() => res.statusText);
    throw new Error(`API ${res.status}: ${detail}`);
  }
  return (await res.json()) as T;
}

export const api = {
  health(): Promise<HealthResponse> {
    return requestJson('/api/health');
  },

  listRoots(): Promise<{ roots: WatchedRoot[] }> {
    return requestJson('/api/roots');
  },

  addRoot(absPath: string, scanImmediately = true): Promise<{ root: WatchedRoot; job_id: string | null }> {
    return requestJson('/api/roots', {
      method: 'POST',
      body: JSON.stringify({ abs_path: absPath, scan_immediately: scanImmediately }),
    });
  },

  deleteRoot(rootId: number): Promise<{ deleted: boolean }> {
    return requestJson(`/api/roots/${rootId}`, { method: 'DELETE' });
  },

  triggerIndex(rootId?: number, force = false): Promise<{ job_ids: string[]; job_id: string | null }> {
    return requestJson('/api/index', {
      method: 'POST',
      body: JSON.stringify({ root_id: rootId ?? null, force }),
    });
  },

  search(
    params: {
      query: string;
      modalities?: Modality[] | null;
      time_from?: number | null;
      time_to?: number | null;
      tag?: string | null;
      starred_only?: boolean;
      apply_inferred_filters?: boolean;
      limit?: number;
    },
    signal?: AbortSignal
  ): Promise<SearchResponse> {
    return requestJson('/api/search', {
      method: 'POST',
      signal,
      body: JSON.stringify({
        query: params.query,
        modalities: params.modalities ?? null,
        time_from: params.time_from ?? null,
        time_to: params.time_to ?? null,
        tag: params.tag ?? null,
        starred_only: params.starred_only ?? false,
        apply_inferred_filters: params.apply_inferred_filters ?? true,
        limit: params.limit ?? 20,
      }),
    });
  },

  getDocument(
    docId: number,
    query = '',
    opts?: { page?: number | null; signal?: AbortSignal }
  ): Promise<DocumentDetailResponse> {
    const sp = new URLSearchParams();
    if (query) sp.set('query', query);
    if (opts?.page != null && opts.page >= 1) sp.set('page', String(opts.page));
    const qs = sp.toString() ? `?${sp.toString()}` : '';
    return requestJson(`/api/documents/${docId}${qs}`, { signal: opts?.signal });
  },

  getPdfPageText(
    docId: number,
    pageNum: number,
    query = '',
    signal?: AbortSignal
  ): Promise<{ chunk: DocumentChunk | null; terms: string[] }> {
    const qs = query ? `?query=${encodeURIComponent(query)}` : '';
    return requestJson(`/api/documents/${docId}/pages/${pageNum}/text${qs}`, { signal });
  },

  getGraph(docId: number, limit = 10, signal?: AbortSignal): Promise<GraphResponse> {
    return requestJson(`/api/graph/${docId}?limit=${limit}`, { signal });
  },

  getGlobalGraph(params?: {
    modality?: Modality | null;
    tag?: string | null;
    starred_only?: boolean;
    min_weight?: number;
    limit_nodes?: number;
  }): Promise<GlobalGraphResponse> {
    const sp = new URLSearchParams();
    if (params?.modality) sp.set('modality', params.modality);
    if (params?.tag) sp.set('tag', params.tag);
    if (params?.starred_only) sp.set('starred_only', 'true');
    if (params?.min_weight != null) sp.set('min_weight', String(params.min_weight));
    if (params?.limit_nodes != null) sp.set('limit_nodes', String(params.limit_nodes));
    const qs = sp.toString() ? `?${sp.toString()}` : '';
    return requestJson(`/api/graph${qs}`);
  },

  listDocuments(): Promise<{ documents: DocumentListItem[] }> {
    return requestJson('/api/documents');
  },

  listTags(): Promise<{ tags: TagCount[] }> {
    return requestJson('/api/tags');
  },

  setDocumentStar(docId: number, starred: boolean): Promise<{ doc_id: number; starred: boolean }> {
    return requestJson(`/api/documents/${docId}/star`, {
      method: 'POST',
      body: JSON.stringify({ starred }),
    });
  },

  setDocumentTags(docId: number, tags: string[]): Promise<{ doc_id: number; tags: string[] }> {
    return requestJson(`/api/documents/${docId}/tags`, {
      method: 'PUT',
      body: JSON.stringify({ tags }),
    });
  },

  addManualEdge(
    srcDocId: number,
    dstDocId: number,
    note = ''
  ): Promise<{ edge: Record<string, unknown> }> {
    return requestJson('/api/graph/manual', {
      method: 'POST',
      body: JSON.stringify({ src_doc_id: srcDocId, dst_doc_id: dstDocId, note }),
    });
  },

  deleteManualEdge(srcDocId: number, dstDocId: number): Promise<{ deleted: boolean }> {
    return requestJson(
      `/api/graph/manual?src_doc_id=${encodeURIComponent(String(srcDocId))}&dst_doc_id=${encodeURIComponent(String(dstDocId))}`,
      { method: 'DELETE' }
    );
  },

  getDiagnostics(): Promise<DiagnosticsResponse> {
    return requestJson('/api/diagnostics');
  },

  retryDocument(docId: number): Promise<{ doc_id: number; result: Record<string, unknown> }> {
    return requestJson(`/api/documents/${docId}/retry`, { method: 'POST' });
  },

  switchModel(
    modelId: string,
    reindexNow = true
  ): Promise<{ model_id: string; dim: number; job_ids: string[] }> {
    return requestJson('/api/settings/model', {
      method: 'POST',
      body: JSON.stringify({ model_id: modelId, reindex_now: reindexNow }),
    });
  },

  updateVisionSettings(params: {
    enabled: boolean;
    ollama_url: string;
    vision_model: string;
    reindex_images?: boolean;
  }): Promise<{ enabled: boolean; ollama_url: string; vision_model: string; job_ids: string[] }> {
    return requestJson('/api/settings/vision', {
      method: 'POST',
      body: JSON.stringify(params),
    });
  },

  openLocalFile(absPath: string, opts?: { line?: number | null; page?: number | null }): Promise<{ opened: boolean; handler: string }> {
    return requestJson('/api/open', {
      method: 'POST',
      body: JSON.stringify({
        abs_path: absPath,
        line: opts?.line ?? null,
        page: opts?.page ?? null,
        prefer_editor: true,
      }),
    });
  },

  subscribeEvents(onEvent: (evt: Record<string, unknown>) => void): () => void {
    const es = new EventSource(resolveAssetUrl('/api/events'));
    es.onmessage = (msg) => {
      try {
        onEvent(JSON.parse(msg.data) as Record<string, unknown>);
      } catch {
        // ignore keepalive / non-json frames
      }
    };
    return () => es.close();
  },

  // ── v1.0 Ask Studio, Path Finder, Analytics, Similarity Radar & Collections ──

  ask(params: {
    question: string;
    modalities?: Modality[] | null;
    tag?: string | null;
    starred_only?: boolean;
    mode?: 'auto' | 'extractive' | 'ollama';
    ollama_model?: string | null;
    max_citations?: number;
    save_history?: boolean;
  }): Promise<AskResponse> {
    return requestJson('/api/ask', {
      method: 'POST',
      body: JSON.stringify(params),
    });
  },

  async askStream(
    params: {
      question: string;
      modalities?: Modality[] | null;
      tag?: string | null;
      starred_only?: boolean;
      mode?: 'auto' | 'extractive' | 'ollama';
      ollama_model?: string | null;
      max_citations?: number;
      save_history?: boolean;
    },
    handlers: {
      onCitations?: (evt: { citations: AskCitation[]; mode: string; model: string | null }) => void;
      onDelta?: (text: string) => void;
      onDone?: (evt: AskResponse) => void;
    },
    signal?: AbortSignal
  ): Promise<void> {
    const res = await fetch(`${getBaseUrl()}/api/ask/stream`, {
      method: 'POST',
      signal,
      headers: {
        'Content-Type': 'application/json',
        ...authHeaders(),
      },
      body: JSON.stringify(params),
    });
    if (!res.ok || !res.body) {
      const detail = await res.text().catch(() => res.statusText);
      throw new Error(`API ${res.status}: ${detail}`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop() ?? '';
      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line.startsWith('data:')) continue;
        const jsonStr = line.slice(5).trim();
        if (!jsonStr) continue;
        try {
          const evt = JSON.parse(jsonStr) as Record<string, unknown>;
          if (evt.type === 'citations') {
            handlers.onCitations?.({
              citations: (evt.citations as AskCitation[]) ?? [],
              mode: String(evt.mode ?? 'extractive'),
              model: (evt.model as string | null) ?? null,
            });
          } else if (evt.type === 'delta' && typeof evt.text === 'string') {
            handlers.onDelta?.(evt.text);
          } else if (evt.type === 'done') {
            handlers.onDone?.({
              history_id: (evt.history_id as number | null) ?? null,
              answer_md: String(evt.answer_md ?? ''),
              citations: (evt.citations as AskCitation[]) ?? [],
              mode: (evt.mode as 'extractive' | 'ollama') ?? 'extractive',
              model: (evt.model as string | null) ?? null,
            });
          }
        } catch {
          // ignore malformed SSE chunk
        }
      }
    }
  },

  listAskHistory(limit = 30): Promise<{ history: AskHistoryItem[] }> {
    return requestJson(`/api/ask/history?limit=${limit}`);
  },

  deleteAskHistory(historyId: number): Promise<{ deleted: boolean }> {
    return requestJson(`/api/ask/history/${historyId}`, { method: 'DELETE' });
  },

  findGraphPath(srcDocId: number, dstDocId: number, maxHops = 5): Promise<GraphPathResponse> {
    return requestJson(
      `/api/graph/path?src_doc_id=${srcDocId}&dst_doc_id=${dstDocId}&max_hops=${maxHops}`
    );
  },

  findSimilarDocuments(docId: number, limit = 8): Promise<SimilarDocsResponse> {
    return requestJson(`/api/documents/${docId}/similar?limit=${limit}`);
  },

  searchByFile(params: {
    filename?: string;
    content_base64?: string;
    abs_path?: string;
    limit?: number;
  }): Promise<SearchByFileResponse> {
    return requestJson('/api/search/by-file', {
      method: 'POST',
      body: JSON.stringify(params),
    });
  },

  getInsights(): Promise<InsightsResponse> {
    return requestJson('/api/analytics/insights');
  },

  getClusters(k?: number): Promise<{ k: number; clusters: TopicCluster[]; total_docs: number }> {
    const qs = k != null ? `?k=${k}` : '';
    return requestJson(`/api/analytics/clusters${qs}`);
  },

  getTimeline(params?: {
    granularity?: 'day' | 'month';
    modality?: Modality | null;
    limit?: number;
  }): Promise<TimelineResponse> {
    const sp = new URLSearchParams();
    if (params?.granularity) sp.set('granularity', params.granularity);
    if (params?.modality) sp.set('modality', params.modality);
    if (params?.limit != null) sp.set('limit', String(params.limit));
    const qs = sp.toString() ? `?${sp.toString()}` : '';
    return requestJson(`/api/analytics/timeline${qs}`);
  },

  listCollections(): Promise<{ collections: CollectionSummary[] }> {
    return requestJson('/api/collections');
  },

  createCollection(params: {
    name: string;
    description?: string;
    color?: string;
    smart_query?: string | null;
  }): Promise<{ collection: CollectionSummary }> {
    return requestJson('/api/collections', {
      method: 'POST',
      body: JSON.stringify(params),
    });
  },

  getCollectionDetail(collectionId: number): Promise<CollectionDetail> {
    return requestJson(`/api/collections/${collectionId}`);
  },

  deleteCollection(collectionId: number): Promise<{ deleted: boolean }> {
    return requestJson(`/api/collections/${collectionId}`, { method: 'DELETE' });
  },

  addCollectionItem(
    collectionId: number,
    docId: number
  ): Promise<{ added: boolean; collection: CollectionDetail }> {
    return requestJson(`/api/collections/${collectionId}/items`, {
      method: 'POST',
      body: JSON.stringify({ doc_id: docId }),
    });
  },

  removeCollectionItem(collectionId: number, docId: number): Promise<{ removed: boolean }> {
    return requestJson(`/api/collections/${collectionId}/items/${docId}`, {
      method: 'DELETE',
    });
  },

  exportCollectionMarkdown(
    collectionId: number
  ): Promise<{ collection_id: number; markdown: string }> {
    return requestJson(`/api/collections/${collectionId}/export`);
  },
};
