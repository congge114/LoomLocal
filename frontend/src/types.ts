export type Modality = 'code' | 'markdown' | 'pdf' | 'image' | 'office';

export interface WatchedRoot {
  id: number;
  abs_path: string;
  ignore_patterns: string[];
  enabled: boolean;
  last_scan_at: number | null;
}

export interface HealthResponse {
  status: string;
  version: string;
  db_path: string;
  vec_metadata_filter_supported: boolean;
  embedding: {
    model_id: string;
    dim: number;
    loaded: boolean;
    backend: string;
    error: string | null;
  };
  ocr: {
    version: string;
    loaded: boolean;
  };
  stats: {
    documents_by_modality: Record<string, number>;
    total_documents: number;
    total_chunks: number;
    total_edges: number;
    failed_documents: number;
  };
  roots_count: number;
}

export interface GraphNeighbor {
  doc_id: number;
  file_name: string;
  rel_path: string;
  abs_path: string;
  modality: Modality;
  title: string | null;
  modified_at: number;
  thumb_url: string | null;
  relation: string;
  weight: number;
  evidence: string;
  all_evidences: string[];
  manual?: boolean;
}

export interface GraphResponse {
  center: {
    id: number;
    file_name: string;
    rel_path: string;
    abs_path: string;
    modality: Modality;
    title: string | null;
    modified_at: number;
    thumb_url: string | null;
  };
  neighbors: GraphNeighbor[];
}

export interface MatchedLocation {
  chunk_id: number;
  symbol_name: string | null;
  start_line: number | null;
  end_line: number | null;
  page_num: number | null;
  snippet: string;
  highlight_spans: [number, number][];
}

export interface SearchHit {
  chunk_id: number;
  doc_id: number;
  score: number;
  fts_score: number | null;
  vec_score: number | null;
  modality: Modality;
  language: string | null;
  file_name: string;
  rel_path: string;
  abs_path: string;
  title: string;
  symbol_name: string | null;
  chunk_type: string;
  start_line: number | null;
  end_line: number | null;
  page_num: number | null;
  modified_at: number;
  thumb_url: string | null;
  snippet: string;
  highlight_spans: [number, number][];
  full_highlight_count: number;
  matched_chunks: number;
  matched_locations: MatchedLocation[];
  related_preview: GraphNeighbor[];
  starred?: boolean;
  tags?: string[];
}

export interface SearchResponse {
  query: string;
  terms: string[];
  vec_mode: string;
  parsed_intent: {
    modalities: Modality[];
    time_from: number | null;
    time_to: number | null;
    time_label: string | null;
    relaxed: boolean;
  };
  results: SearchHit[];
}

export interface OcrBox {
  text: string;
  score: number;
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface DocumentChunk {
  id: number;
  doc_id: number;
  chunk_index: number;
  chunk_type: string;
  symbol_name: string | null;
  raw_text: string;
  start_line: number | null;
  end_line: number | null;
  page_num: number | null;
  highlight_spans: [number, number][];
  bbox_data: {
    kind?: string;
    width?: number;
    height?: number;
    boxes?: OcrBox[];
    slide_num?: number;
    slide_title?: string;
    body?: string;
    notes?: string;
    cell_num?: number;
    cell_type?: string;
    source?: string;
    output?: string;
  } | null;
}

export interface DocumentDetailResponse {
  document: {
    id: number;
    file_name: string;
    rel_path: string;
    abs_path: string;
    modality: Modality;
    language: string | null;
    title: string | null;
    modified_at: number;
    page_count?: number | null;
    starred?: boolean;
    tags?: string[];
    file_url: string;
    thumb_url: string | null;
  };
  full_text: string | null;
  chunks: DocumentChunk[];
  terms: string[];
}

export interface FailedDocument {
  id: number;
  root_id: number;
  file_name: string;
  rel_path: string;
  abs_path: string;
  modality: Modality;
  error_msg: string | null;
  modified_at: number;
  indexed_at: number;
}

export interface AvailableModel {
  id: string;
  dim: number;
  label: string;
  active: boolean;
}

export interface VisionSettingsInfo {
  enabled: boolean;
  ollama_url: string;
  vision_model: string;
  ollama_probe: {
    reachable: boolean;
    models: string[];
    error: string | null;
  };
}

export interface DiagnosticsResponse {
  active_model: string;
  embedding: HealthResponse['embedding'];
  failed_documents: FailedDocument[];
  available_models: AvailableModel[];
  vision?: VisionSettingsInfo;
}

export interface TagCount {
  tag: string;
  count: number;
}

export interface DocumentListItem {
  id: number;
  file_name: string;
  rel_path: string;
  abs_path: string;
  modality: Modality;
  language: string | null;
  title: string | null;
  modified_at: number;
  starred: boolean;
  tags: string[];
}

export interface GlobalGraphNode {
  id: number;
  file_name: string;
  rel_path: string;
  modality: Modality;
  title: string | null;
  modified_at: number;
  degree: number;
  starred: boolean;
  tags: string[];
}

export interface GlobalGraphEdge {
  src: number;
  dst: number;
  relation: string;
  weight: number;
  evidence: string;
  manual: boolean;
}

export interface GlobalGraphResponse {
  nodes: GlobalGraphNode[];
  edges: GlobalGraphEdge[];
  stats: {
    node_count: number;
    edge_count: number;
    isolated_count: number;
  };
}

export interface AskCitation {
  cid: number;
  doc_id: number;
  chunk_id: number;
  file_name: string;
  rel_path: string;
  modality: Modality;
  title: string | null;
  symbol_name: string | null;
  start_line: number | null;
  end_line: number | null;
  page_num: number | null;
  excerpt: string;
  highlight_spans: { start: number; end: number }[];
  score: number;
  reason: string;
}

export interface AskResponse {
  history_id: number | null;
  answer_md: string;
  citations: AskCitation[];
  mode: 'extractive' | 'ollama';
  model: string | null;
}

export interface AskHistoryItem {
  id: number;
  question: string;
  answer_md: string;
  citations: AskCitation[];
  mode: string;
  model: string | null;
  created_at: number;
}

export interface GraphPathResponse {
  found: boolean;
  src_doc_id: number;
  dst_doc_id: number;
  hops: number;
  nodes: {
    id: number;
    file_name: string;
    rel_path: string;
    modality: Modality;
    title: string | null;
  }[];
  edges: GlobalGraphEdge[];
}

export interface AnalyticsDoc {
  id: number;
  doc_id: number;
  file_name: string;
  rel_path: string;
  modality: Modality;
  title: string | null;
  modified_at: number;
  content_hash?: string;
  file_size?: number;
  starred: boolean;
  tags: string[];
  thumb_url: string | null;
}

export interface TopicCluster {
  id: number;
  cluster_id: number;
  label: string;
  keywords: string[];
  color_index: number;
  doc_ids: number[];
  documents: AnalyticsDoc[];
  count: number;
}

export interface DuplicateGroup {
  type: 'exact' | 'semantic';
  similarity: number;
  documents: AnalyticsDoc[];
  doc_ids: number[];
}

export interface InsightsResponse {
  summary: {
    total_docs: number;
    total_chunks: number;
    total_bytes: number;
    auto_edges: number;
    manual_edges: number;
    starred_count: number;
    tag_count: number;
    cluster_count: number;
    documents_by_modality: Record<string, number>;
  };
  clusters: TopicCluster[];
  duplicates: DuplicateGroup[];
  islands: AnalyticsDoc[];
  top_entities: {
    name: string;
    entity_type: string;
    doc_count: number;
  }[];
}

export interface TimelineBucket {
  key: string;
  count: number;
  by_modality: Record<string, number>;
}

export interface TimelineItem extends AnalyticsDoc {
  cluster_id: number;
  cluster_label: string;
  edge_count: number;
}

export interface TimelineResponse {
  granularity: 'day' | 'month';
  buckets: TimelineBucket[];
  items: TimelineItem[];
}

export interface SimilarDocItem extends AnalyticsDoc {
  similarity: number;
  best_chunk_id: number | null;
  start_line: number | null;
  page_num: number | null;
  snippet: string;
  relation_hint: string;
}

export interface SimilarDocsResponse {
  source: AnalyticsDoc | null;
  similar: SimilarDocItem[];
}

export interface SearchByFileResponse {
  source_file: string;
  detected_modality: string;
  extracted_preview: string;
  terms: string[];
  results: SearchHit[];
}

export interface CollectionSummary {
  id: number;
  name: string;
  description: string;
  color: string;
  smart_query: string | null;
  created_at: number;
  updated_at: number;
  item_count: number;
  doc_ids: number[];
}

export interface CollectionDetail extends CollectionSummary {
  documents: (AnalyticsDoc & { added_at?: number })[];
}
