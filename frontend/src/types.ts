export type ConnectionState = "connecting" | "connected" | "reconnecting" | "closed";

export type MonitorEventName =
  | "session_created"
  | "tool_start"
  | "assistant_call"
  | "task_result"
  | "task_cancelled"
  | "error"
  | string;

export interface MonitorMessage {
  type: "monitor_event";
  event: MonitorEventName;
  message: string;
  data: Record<string, unknown>;
  timestamp: string;
  task_id?: string;
  seq?: number;
}

export interface RagSource {
  rank: number;
  source: string;
  source_path: string;
  chunk_index: number;
  heading: string;
  score: number;
  dense_score: number | null;
  text: string;
}

export interface RagSourceTrace {
  kb: string;
  question: string;
  grounded: boolean;
  gate_score: number;
  threshold: number;
  sources: RagSource[];
}

export interface PongMessage {
  type: "pong";
  message: string;
}

export type SocketMessage = MonitorMessage | PongMessage;

export interface TaskResponse {
  status: "started" | string;
  thread_id: string;
  task_id: string;
}

export interface TaskSnapshot {
  task_id: string;
  thread_id: string;
  status: "queued" | "running" | "cancelling" | "succeeded" | "failed" | "cancelled" | "interrupted";
  query: string;
  result: string;
  error_code: string;
  error_message: string;
  output?: AgentOutput | null;
}

export interface AgentOutput {
  schema_version: "2.0" | "3.0";
  status: "success" | "partial" | "refused" | "failed";
  answer: string;
  sources: Array<{ source_id: string; type: string; title: string; uri: string; locator: string; excerpt: string }>;
  artifacts: Array<{ path: string; title: string }>;
  warnings: string[];
  claims?: Array<{ claim_id: string; subject: string; attribute: string; value: string; unit: string;
    confidence: "high" | "medium" | "low" | "unverified";
    decision: "supported" | "selected" | "conflict" | "superseded" | "unverified";
    reasons: string[]; evidence_ids: string[] }>;
}

export interface CancelTaskResponse {
  status: "cancelled" | "cancelling" | string;
  thread_id: string;
  message?: string;
}

export interface UploadResponse {
  status: "uploaded" | string;
  files: string[];
}

export interface KnowledgeBaseSummary {
  name: string;
  chunk_count: number;
  doc_count: number;
  kb_version: number;
  revision_count: number;
  embedding: string;
  updated_at: string;
  data_version: number;
  filter_fields: string[];
  backend: string;
  recommendation: string;
}

export interface KnowledgeBaseListResponse {
  default_kb: string;
  knowledge_bases: KnowledgeBaseSummary[];
}

export interface KnowledgeBaseChunkPreview {
  chunk_index: number;
  heading: string;
  text: string;
}

export interface KnowledgeBaseDocument {
  document_key: string;
  display_name: string;
  source: string;
  doc_id: string;
  revision_id: string;
  effective_from: string;
  updated_at: string;
  chunk_count: number;
  total_chars: number;
  summary: string;
  previews: KnowledgeBaseChunkPreview[];
  metadata: Record<string, unknown>;
}

export interface KnowledgeBaseVersionEntry {
  version: number;
  revision_count: number;
  action: "create" | "ingest" | "update" | "delete" | string;
  timestamp: string;
  files: string[];
  chunks_added: number;
  chunks_replaced: number;
  chunks_deleted: number;
  doc_count: number;
  total_chunks: number;
}

export interface KnowledgeBaseDetailResponse {
  name: string;
  chunk_count: number;
  doc_count: number;
  kb_version: number;
  revision_count: number;
  updated_at: string;
  embedding: string;
  backend: string;
  filter_fields: string[];
  version_history: KnowledgeBaseVersionEntry[];
  documents: KnowledgeBaseDocument[];
}

export interface DocumentManifestItem {
  filename: string;
  document_key?: string;
  display_name?: string;
  revision_id?: string;
  effective_from?: string;
}

export interface IngestReport {
  kb: string;
  files_total: number;
  files_indexed: number;
  files_skipped: number;
  chunks_added: number;
  chunks_replaced: number;
  total_chunks: number;
  doc_count: number;
  kb_version: number;
  revision_count: number;
  elapsed: number;
  warnings: string[];
}

export interface KnowledgeBaseIngestResponse {
  status: "indexed" | string;
  report: IngestReport;
}

export interface KnowledgeBaseDeleteDocResponse {
  status: "deleted" | string;
  result: {
    kb: string;
    document_key: string;
    display_name: string;
    chunks_deleted: number;
    total_chunks: number;
    doc_count: number;
    kb_version: number;
    revision_count: number;
  };
}

export interface OutputFile {
  name: string;
  type: "file" | string;
  path: string;
  size: number;
  mtime: number;
}

export interface FileListResponse {
  files?: OutputFile[];
  error?: string;
}

export interface UploadedItem {
  uid: string;
  name: string;
  size: number;
  raw: File;
}

// ─── 历史会话类型 ──────────────────────────────────────────

export interface SessionSummary {
  thread_id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface SessionMessage {
  role: string;
  content: string;
  events_json: string;
  created_at: string;
}

export interface SessionDetail {
  session: SessionSummary;
  messages: SessionMessage[];
  session_path?: string;
}

export interface SessionListResponse {
  sessions: SessionSummary[];
  error?: string;
}

export interface ChatTurn {
  id: string;
  content: string;
  events: MonitorMessage[];
  files: OutputFile[];
  isRunning: boolean;
  result: string;
  timestamp: string;
}
