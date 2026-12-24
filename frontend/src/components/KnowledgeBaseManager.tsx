import {
  ChevronDown,
  ChevronRight,
  Database,
  FileText,
  History,
  Loader2,
  Plus,
  RefreshCw,
  Trash2,
  UploadCloud,
  X
} from "lucide-react";
import { useEffect, useRef, useState, type ChangeEvent, type DragEvent, type KeyboardEvent, type ReactNode } from "react";
import {
  deleteKnowledgeBaseDocument,
  getKnowledgeBaseDetail,
  ingestKnowledgeBase,
  listKnowledgeBases
} from "../lib/api";
import { cn } from "../lib/utils";
import type {
  DocumentManifestItem,
  IngestReport,
  KnowledgeBaseDetailResponse,
  KnowledgeBaseDocument,
  KnowledgeBaseSummary
} from "../types";
import { Alert } from "./ui/alert";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import { Input } from "./ui/input";
import { Sheet } from "./ui/sheet";

export interface KnowledgeBaseManagerProps {
  open: boolean;
  onClose: () => void;
}

interface PendingUploadItem {
  uid: string;
  file: File;
  displayName: string;
  replaceKey: string;
}

const ACTION_LABEL: Record<string, string> = {
  create: "新建入库",
  ingest: "新增文档",
  update: "更新文档",
  delete: "删除文档"
};

function formatFileSize(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function stripExtension(filename: string): string {
  const idx = filename.lastIndexOf(".");
  if (idx <= 0) {
    return filename;
  }
  return filename.slice(0, idx);
}

export function KnowledgeBaseManager({ onClose, open }: KnowledgeBaseManagerProps) {
  const [bases, setBases] = useState<KnowledgeBaseSummary[]>([]);
  const [kbName, setKbName] = useState("");
  const [detail, setDetail] = useState<KnowledgeBaseDetailResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [expandedDocKey, setExpandedDocKey] = useState<string | null>(null);
  const [showHistory, setShowHistory] = useState(false);
  const [confirmDeleteKey, setConfirmDeleteKey] = useState<string | null>(null);
  const [deletingKey, setDeletingKey] = useState<string | null>(null);
  const [pendingFiles, setPendingFiles] = useState<PendingUploadItem[]>([]);
  const [replacingTarget, setReplacingTarget] = useState<{
    documentKey: string;
    displayName: string;
  } | null>(null);
  const [loading, setLoading] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [report, setReport] = useState<IngestReport | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const nameInputRef = useRef<HTMLInputElement | null>(null);
  const uploadSectionRef = useRef<HTMLDivElement | null>(null);

  const trimmedKbName = kbName.trim();
  const current = bases.find((item) => item.name === trimmedKbName) ?? null;

  async function refreshList(preferKb?: string) {
    try {
      const response = await listKnowledgeBases();
      setBases(response.knowledge_bases);
      if (preferKb !== undefined) {
        setKbName(preferKb);
      } else {
        setKbName((prev) => prev || response.knowledge_bases[0]?.name || response.default_kb);
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "知识库列表加载失败");
    }
  }

  async function refreshDetail(targetKb: string) {
    if (!targetKb) {
      setDetail(null);
      return;
    }
    setDetailLoading(true);
    try {
      const response = await getKnowledgeBaseDetail(targetKb);
      setDetail(response);
    } catch (reason) {
      setDetail(null);
      setError(reason instanceof Error ? reason.message : "加载知识库文档失败");
    } finally {
      setDetailLoading(false);
    }
  }

  useEffect(() => {
    if (open) {
      setError("");
      setNotice("");
      void refreshList();
    }
  }, [open]);

  useEffect(() => {
    if (!open || !current) {
      setDetail(null);
      setExpandedDocKey(null);
      setConfirmDeleteKey(null);
      setReplacingTarget(null);
      return;
    }
    let cancelled = false;
    setDetailLoading(true);
    setExpandedDocKey(null);
    setConfirmDeleteKey(null);
    setReplacingTarget(null);
    getKnowledgeBaseDetail(current.name)
      .then((response) => {
        if (!cancelled) {
          setDetail(response);
        }
      })
      .catch((reason) => {
        if (!cancelled) {
          setDetail(null);
          setError(reason instanceof Error ? reason.message : "加载知识库文档失败");
        }
      })
      .finally(() => {
        if (!cancelled) {
          setDetailLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [open, current?.name]);

  function appendFiles(incoming: FileList | File[]) {
    const next = Array.from(incoming);
    if (next.length === 0) {
      return;
    }
    setPendingFiles((prev) => {
      const seen = new Set(prev.map((item) => `${item.file.name}-${item.file.size}`));
      const merged = [...prev];
      next.forEach((file, index) => {
        const dedupKey = `${file.name}-${file.size}`;
        if (seen.has(dedupKey)) {
          return;
        }
        seen.add(dedupKey);
        const bindReplace =
          replacingTarget && prev.length === 0 && index === 0 ? replacingTarget : null;
        merged.push({
          uid: `${file.name}-${file.size}-${Date.now()}-${index}`,
          file,
          displayName: bindReplace ? bindReplace.displayName : stripExtension(file.name),
          replaceKey: bindReplace ? bindReplace.documentKey : ""
        });
      });
      return merged;
    });
  }

  const handle = {
    openChange(nextOpen: boolean) {
      if (!nextOpen) {
        onClose();
      }
    },
    kbNameChange(event: ChangeEvent<HTMLInputElement>) {
      setKbName(event.target.value);
      setNotice("");
      setReport(null);
    },
    createNewKb() {
      setKbName("");
      setDetail(null);
      setShowHistory(false);
      setReplacingTarget(null);
      setNotice("");
      setReport(null);
      setError("");
      setPendingFiles((prev) => prev.map((item) => ({ ...item, replaceKey: "" })));
      window.setTimeout(() => {
        nameInputRef.current?.focus();
      }, 0);
    },
    pickExistingKb(name: string) {
      setKbName(name);
      setShowHistory(false);
      setNotice("");
      setReport(null);
      setError("");
      setPendingFiles((prev) => prev.map((item) => ({ ...item, replaceKey: "" })));
    },
    toggleHistory() {
      setShowHistory((prev) => !prev);
    },
    toggleDocPreview(docKey: string) {
      setExpandedDocKey((prev) => (prev === docKey ? null : docKey));
    },
    startUpdateDocument(doc: KnowledgeBaseDocument) {
      setReplacingTarget({
        documentKey: doc.document_key,
        displayName: doc.display_name
      });
      setNotice("");
      setReport(null);
      setError("");
      uploadSectionRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
      fileInputRef.current?.click();
    },
    clearReplacingTarget() {
      setReplacingTarget(null);
    },
    requestDeleteDocument(docKey: string) {
      setConfirmDeleteKey((prev) => (prev === docKey ? null : docKey));
    },
    async confirmDeleteDocument(doc: KnowledgeBaseDocument) {
      if (!current) {
        return;
      }
      setDeletingKey(doc.document_key);
      setError("");
      setNotice("");
      try {
        const response = await deleteKnowledgeBaseDocument(current.name, doc.document_key);
        setConfirmDeleteKey(null);
        if (expandedDocKey === doc.document_key) {
          setExpandedDocKey(null);
        }
        setNotice(
          `已移除「${response.result.display_name}」（清理 ${response.result.chunks_deleted} 个旧片段），当前版本 v${response.result.kb_version}（累计修改 ${response.result.revision_count} 次）`
        );
        await refreshList(current.name);
        await refreshDetail(current.name);
      } catch (reason) {
        setError(reason instanceof Error ? reason.message : "删除文档失败");
      } finally {
        setDeletingKey(null);
      }
    },
    triggerFilePicker() {
      fileInputRef.current?.click();
    },
    dropzoneKeyDown(event: KeyboardEvent<HTMLDivElement>) {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        handle.triggerFilePicker();
      }
    },
    fileInputChange(event: ChangeEvent<HTMLInputElement>) {
      if (event.target.files) {
        appendFiles(event.target.files);
      }
      event.target.value = "";
    },
    dragOver(event: DragEvent<HTMLDivElement>) {
      event.preventDefault();
      setIsDragging(true);
    },
    dragLeave() {
      setIsDragging(false);
    },
    drop(event: DragEvent<HTMLDivElement>) {
      event.preventDefault();
      setIsDragging(false);
      if (event.dataTransfer.files) {
        appendFiles(event.dataTransfer.files);
      }
    },
    removeFile(uid: string) {
      setPendingFiles((prev) => prev.filter((item) => item.uid !== uid));
    },
    updateFileDisplayName(uid: string, value: string) {
      setPendingFiles((prev) =>
        prev.map((item) => (item.uid === uid ? { ...item, displayName: value } : item))
      );
    },
    updateFileReplaceKey(uid: string, replaceKey: string) {
      const targetDoc = detail?.documents.find((doc) => doc.document_key === replaceKey);
      setPendingFiles((prev) =>
        prev.map((item) => {
          if (item.uid !== uid) {
            return item;
          }
          return {
            ...item,
            replaceKey,
            displayName: targetDoc ? targetDoc.display_name : item.displayName
          };
        })
      );
    },
    async ingest() {
      if (!trimmedKbName || pendingFiles.length === 0) {
        setError("请先填写知识库名称，再选择至少一个文件");
        return;
      }
      setLoading(true);
      setError("");
      setNotice("");
      setReport(null);
      try {
        const manifest: DocumentManifestItem[] = pendingFiles.map((item) => {
          const cleanDisplay = item.displayName.trim() || stripExtension(item.file.name);
          const logicalKey = item.replaceKey.trim() || cleanDisplay;
          return {
            filename: item.file.name,
            document_key: logicalKey,
            display_name: cleanDisplay
          };
        });
        const response = await ingestKnowledgeBase({
          kbName: trimmedKbName,
          files: pendingFiles.map((item) => item.file),
          documentManifest: manifest
        });
        setReport(response.report);
        setPendingFiles([]);
        setReplacingTarget(null);
        await refreshList(trimmedKbName);
        await refreshDetail(trimmedKbName);
      } catch (reason) {
        setError(reason instanceof Error ? reason.message : "入库失败");
      } finally {
        setLoading(false);
      }
    }
  };

  const kbChips: ReactNode[] = [];
  for (const base of bases) {
    const active = base.name === trimmedKbName;
    const versionTag = base.kb_version > 0 ? `v${base.kb_version}` : "空";
    kbChips.push(
      <button
        className={cn(
          "inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs transition-colors",
          active
            ? "border-foreground bg-foreground text-background"
            : "border-border bg-surface text-muted-foreground hover:border-border-strong hover:text-foreground"
        )}
        key={base.name}
        onClick={() => handle.pickExistingKb(base.name)}
        type="button"
      >
        <Database className="size-3 shrink-0" strokeWidth={1.75} aria-hidden />
        <span>{base.name}</span>
        <span className="font-mono text-[10px] opacity-75 tabular-nums">
          {versionTag} · {base.doc_count}篇
        </span>
      </button>
    );
  }

  const existingDocs = detail?.documents ?? [];
  const docItems: ReactNode[] = [];
  for (const doc of existingDocs) {
    const expanded = expandedDocKey === doc.document_key;
    const confirmingDelete = confirmDeleteKey === doc.document_key;
    const isDeleting = deletingKey === doc.document_key;
    const metaBadges: ReactNode[] = [];
    const metaEntries = Object.entries(doc.metadata || {}).slice(0, 3);
    for (const [key, val] of metaEntries) {
      metaBadges.push(
        <span
          className="rounded border border-border bg-background px-1.5 py-0.5 text-[10px] text-muted-foreground"
          key={key}
        >
          {key}: {String(val)}
        </span>
      );
    }

    const previewBlocks: ReactNode[] = [];
    if (expanded) {
      for (const chunk of doc.previews) {
        previewBlocks.push(
          <div
            className="rounded-md border border-border/80 bg-background px-2.5 py-2 text-xs leading-relaxed"
            key={`${doc.document_key}-${chunk.chunk_index}`}
          >
            <div className="mb-1 flex items-center justify-between gap-2 text-[10px] text-muted-foreground">
              <span className="truncate font-medium text-foreground/80">
                {chunk.heading || `片段 #${chunk.chunk_index + 1}`}
              </span>
              <span className="shrink-0 font-mono tabular-nums">#{chunk.chunk_index + 1}</span>
            </div>
            <p className="whitespace-pre-wrap text-[11px] text-muted-foreground">{chunk.text}</p>
          </div>
        );
      }
    }

    docItems.push(
      <li
        className="rounded-lg border border-border bg-surface/80 p-3 transition-colors hover:border-border-strong"
        key={doc.document_key}
      >
        <div className="flex items-start justify-between gap-2">
          <button
            className="flex min-w-0 flex-1 items-start gap-2 text-start"
            onClick={() => handle.toggleDocPreview(doc.document_key)}
            type="button"
          >
            <span className="mt-0.5 text-muted-foreground">
              {expanded ? (
                <ChevronDown className="size-3.5" strokeWidth={1.75} aria-hidden />
              ) : (
                <ChevronRight className="size-3.5" strokeWidth={1.75} aria-hidden />
              )}
            </span>
            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center gap-1.5">
                <FileText className="size-3.5 shrink-0 text-foreground/75" strokeWidth={1.75} aria-hidden />
                <span className="truncate text-xs font-semibold text-foreground">{doc.display_name}</span>
                <span className="font-mono text-[10px] text-muted-foreground tabular-nums">
                  {doc.chunk_count} 段 · {doc.total_chars.toLocaleString()} 字
                </span>
              </div>
              {doc.summary ? (
                <p className="mt-1 line-clamp-2 text-[11px] leading-relaxed text-muted-foreground">
                  {doc.summary}
                </p>
              ) : null}
              <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                {doc.updated_at ? (
                  <span className="font-mono text-[10px] text-muted-foreground/80 tabular-nums">
                    {doc.updated_at}
                  </span>
                ) : null}
                {doc.revision_id ? (
                  <span className="font-mono text-[10px] text-muted-foreground/80">
                    rev:{doc.revision_id.slice(0, 8)}
                  </span>
                ) : null}
                {metaBadges}
              </div>
            </div>
          </button>

          <div className="flex shrink-0 items-center gap-1">
            <button
              className="inline-flex h-6 items-center gap-1 rounded border border-border bg-background px-2 text-[11px] text-muted-foreground transition-colors hover:border-border-strong hover:text-foreground"
              disabled={loading || isDeleting}
              onClick={() => handle.startUpdateDocument(doc)}
              title="上传新文件替换这篇文档并清理旧版本"
              type="button"
            >
              <RefreshCw className="size-3" strokeWidth={1.75} aria-hidden />
              <span>更新</span>
            </button>
            {confirmingDelete ? (
              <button
                className="inline-flex h-6 items-center gap-1 rounded border border-destructive bg-destructive px-2 text-[11px] font-medium text-white transition-colors hover:opacity-90"
                disabled={isDeleting}
                onClick={() => {
                  void handle.confirmDeleteDocument(doc);
                }}
                type="button"
              >
                {isDeleting ? <Loader2 className="size-3 animate-spin" aria-hidden /> : null}
                <span>确认删除</span>
              </button>
            ) : (
              <button
                aria-label={`删除 ${doc.display_name}`}
                className="inline-flex size-6 items-center justify-center rounded border border-transparent text-muted-foreground transition-colors hover:border-border hover:bg-background hover:text-destructive"
                disabled={loading || isDeleting}
                onClick={() => handle.requestDeleteDocument(doc.document_key)}
                title="删除此文档并清理旧向量"
                type="button"
              >
                <Trash2 className="size-3.5" strokeWidth={1.75} aria-hidden />
              </button>
            )}
          </div>
        </div>

        {expanded && previewBlocks.length > 0 ? (
          <div className="mt-2.5 space-y-1.5 border-t border-border/80 pt-2.5">
            <div className="text-[10px] font-medium tracking-wide text-muted-foreground">
              内容节选（展示前 {previewBlocks.length} / {doc.chunk_count} 段）
            </div>
            {previewBlocks}
          </div>
        ) : null}
      </li>
    );
  }

  const historyItems: ReactNode[] = [];
  if (showHistory && detail) {
    for (const entry of detail.version_history) {
      const label = ACTION_LABEL[entry.action] || entry.action;
      historyItems.push(
        <li
          className="flex flex-col gap-0.5 rounded-md border border-border/80 bg-background px-2.5 py-2 text-[11px]"
          key={`${entry.version}-${entry.timestamp}-${entry.action}`}
        >
          <div className="flex items-center justify-between gap-2">
            <span className="font-medium text-foreground">
              <span className="font-mono text-accent">v{entry.version}</span> · {label}
            </span>
            <span className="font-mono text-[10px] text-muted-foreground tabular-nums">
              {entry.timestamp}
            </span>
          </div>
          <div className="text-muted-foreground">
            {entry.files.length > 0 ? `文件：${entry.files.join("、")}` : "批次变更"}
          </div>
          <div className="font-mono text-[10px] text-muted-foreground tabular-nums">
            +{entry.chunks_added} 新增 / {entry.chunks_replaced} 替换 / -{entry.chunks_deleted} 删除 · 共{" "}
            {entry.doc_count} 篇 ({entry.total_chunks} 段)
          </div>
        </li>
      );
    }
  }

  const fileRows: ReactNode[] = [];
  for (const item of pendingFiles) {
    const replaceOptions: ReactNode[] = [
      <option key="__new__" value="">
        作为新文档入库（按下方名称）
      </option>
    ];
    for (const doc of existingDocs) {
      replaceOptions.push(
        <option key={doc.document_key} value={doc.document_key}>
          替换已有文档：{doc.display_name}
        </option>
      );
    }

    fileRows.push(
      <li
        className="space-y-2 rounded-lg border border-border bg-surface p-2.5 text-xs"
        key={item.uid}
      >
        <div className="flex items-center justify-between gap-2">
          <span className="flex min-w-0 items-center gap-1.5">
            <FileText className="size-3.5 shrink-0 text-muted-foreground" strokeWidth={1.75} aria-hidden />
            <span className="truncate text-[11px] text-muted-foreground" title={item.file.name}>
              原文件：{item.file.name}
            </span>
          </span>
          <span className="flex shrink-0 items-center gap-1.5">
            <span className="font-mono text-[10px] text-muted-foreground tabular-nums">
              {formatFileSize(item.file.size)}
            </span>
            <button
              aria-label={`移除 ${item.file.name}`}
              className="inline-flex size-5 items-center justify-center rounded text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
              disabled={loading}
              onClick={() => handle.removeFile(item.uid)}
              type="button"
            >
              <X className="size-3.5" strokeWidth={1.75} aria-hidden />
            </button>
          </span>
        </div>

        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          <div className="space-y-1">
            <label className="text-[11px] text-muted-foreground" htmlFor={`doc-name-${item.uid}`}>
              自定义文档名称
            </label>
            <Input
              className="h-8 text-xs"
              disabled={loading}
              id={`doc-name-${item.uid}`}
              onChange={(event) => handle.updateFileDisplayName(item.uid, event.target.value)}
              placeholder="输入展示名称"
              value={item.displayName}
            />
          </div>
          {existingDocs.length > 0 ? (
            <div className="space-y-1">
              <label className="text-[11px] text-muted-foreground" htmlFor={`doc-replace-${item.uid}`}>
                版本更新策略
              </label>
              <select
                className="h-8 w-full rounded-md border border-border bg-background px-2 text-xs text-foreground outline-hidden transition-colors focus:border-foreground"
                disabled={loading}
                id={`doc-replace-${item.uid}`}
                onChange={(event) => handle.updateFileReplaceKey(item.uid, event.target.value)}
                value={item.replaceKey}
              >
                {replaceOptions}
              </select>
            </div>
          ) : null}
        </div>
      </li>
    );
  }

  let reviewSection: ReactNode = null;
  if (current) {
    const versionDisplay = detail ? detail.kb_version : current.kb_version;
    const revisionDisplay = detail ? detail.revision_count : current.revision_count;
    const docCountDisplay = detail ? detail.doc_count : current.doc_count;
    const chunkCountDisplay = detail ? detail.chunk_count : current.chunk_count;

    reviewSection = (
      <div className="space-y-3 rounded-lg border border-border bg-surface/40 p-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-semibold text-foreground">知识库内容审阅</span>
            <Badge variant="default">v{versionDisplay}</Badge>
            <span className="font-mono text-[11px] text-muted-foreground tabular-nums">
              修改 {revisionDisplay} 次 · {docCountDisplay} 篇 · {chunkCountDisplay} 段
            </span>
          </div>
          <button
            className="inline-flex items-center gap-1 rounded-md border border-border bg-background px-2 py-1 text-[11px] text-muted-foreground transition-colors hover:border-border-strong hover:text-foreground"
            onClick={handle.toggleHistory}
            type="button"
          >
            <History className="size-3" strokeWidth={1.75} aria-hidden />
            <span>{showHistory ? "收起版本记录" : "版本记录"}</span>
          </button>
        </div>

        {showHistory ? (
          <div className="space-y-1.5 border-y border-border/80 py-2.5">
            <div className="text-[11px] font-medium text-muted-foreground">最近版本变更</div>
            {historyItems.length > 0 ? (
              <ul className="max-h-44 space-y-1.5 overflow-y-auto pr-1" role="list">
                {historyItems}
              </ul>
            ) : (
              <p className="text-[11px] text-muted-foreground">
                暂无历史变更记录（该库在启用版本记录前已存在，下次更新将自动记为 v{versionDisplay + 1}）。
              </p>
            )}
          </div>
        ) : null}

        {detailLoading ? (
          <div className="flex items-center gap-2 py-4 text-xs text-muted-foreground">
            <Loader2 className="size-3.5 animate-spin" aria-hidden />
            <span>正在加载库内文档清单…</span>
          </div>
        ) : docItems.length > 0 ? (
          <ul className="max-h-72 space-y-2 overflow-y-auto pr-1" role="list">
            {docItems}
          </ul>
        ) : (
          <p className="py-3 text-center text-xs text-muted-foreground">当前知识库暂无文档，请在下方上传。</p>
        )}
      </div>
    );
  }

  return (
    <Sheet
      className="max-w-[560px]"
      description="先设定或选择知识库，再批量上传文档。点击文档可展开审阅片段，更新或删除时自动清理旧版本并递增版本号。"
      onOpenChange={handle.openChange}
      open={open}
      side="left"
      title="知识库管理"
    >
      <div className="space-y-5">
        <div className="space-y-2">
          <div className="flex items-center justify-between gap-2">
            <label className="text-xs font-medium text-foreground" htmlFor="kb-name-input">
              目标知识库名称 <span className="text-destructive">*</span>
            </label>
            <button
              className="inline-flex items-center gap-1 rounded-md border border-border bg-surface px-2 py-1 text-[11px] font-medium text-foreground transition-colors hover:border-border-strong hover:bg-muted"
              onClick={handle.createNewKb}
              type="button"
            >
              <Plus className="size-3" strokeWidth={2} aria-hidden />
              <span>新建知识库</span>
            </button>
          </div>
          <Input
            id="kb-name-input"
            onChange={handle.kbNameChange}
            placeholder="输入新的知识库名称，或点击下方已有知识库"
            ref={nameInputRef}
            value={kbName}
          />
          {trimmedKbName ? (
            <p className="text-[11px] text-muted-foreground">
              {current
                ? `已选中现有知识库「${current.name}」（当前 v${current.kb_version}），本次上传将升级至 v${current.kb_version + 1}。`
                : `将新建知识库「${trimmedKbName}」（初始版本 v1），随后可一次性选择多个文件入库。`}
            </p>
          ) : null}
          {kbChips.length > 0 ? <div className="flex flex-wrap gap-1.5 pt-1">{kbChips}</div> : null}
        </div>

        {reviewSection}

        <div className="space-y-2" ref={uploadSectionRef}>
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-foreground">批量上传文档</span>
            {replacingTarget ? (
              <span className="inline-flex items-center gap-1 rounded-full bg-accent-soft px-2 py-0.5 text-[11px] font-medium text-accent">
                <span>正在更新：{replacingTarget.displayName}</span>
                <button
                  aria-label="取消替换模式"
                  onClick={handle.clearReplacingTarget}
                  type="button"
                >
                  <X className="size-3" strokeWidth={2} aria-hidden />
                </button>
              </span>
            ) : null}
          </div>

          <input
            className="hidden"
            multiple
            onChange={handle.fileInputChange}
            ref={fileInputRef}
            type="file"
          />
          <div
            className={cn(
              "flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed px-4 py-6 text-center transition-colors",
              isDragging
                ? "border-accent bg-accent-soft/60"
                : "border-border-strong bg-surface/60 hover:border-foreground/40 hover:bg-surface"
            )}
            onClick={handle.triggerFilePicker}
            onDragLeave={handle.dragLeave}
            onDragOver={handle.dragOver}
            onDrop={handle.drop}
            onKeyDown={handle.dropzoneKeyDown}
            role="button"
            tabIndex={0}
          >
            <div className="mb-2 flex size-9 items-center justify-center rounded-md border border-border bg-background text-foreground shadow-2xs">
              <UploadCloud className="size-4" strokeWidth={1.75} aria-hidden />
            </div>
            <p className="text-sm font-medium text-foreground">
              点击或拖入 PDF、Word、Markdown、文本、CSV 或图片
            </p>
            <p className="mt-1 text-xs text-muted-foreground">
              单文件上限 50MB，可一次选择多个文件，入库前可逐篇自定义名称或指定替换旧文档
            </p>
          </div>

          {fileRows.length > 0 ? (
            <ul className="space-y-2 pt-1" role="list">
              {fileRows}
            </ul>
          ) : null}
        </div>

        {loading ? (
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs text-muted-foreground">
              <span>正在切块、向量化并同步清理旧版本…</span>
              <Loader2 className="size-3.5 animate-spin text-accent" aria-hidden />
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-muted">
              <div className="h-full w-2/3 animate-pulse rounded-full bg-accent" />
            </div>
          </div>
        ) : null}

        {error ? <Alert title={error} variant="destructive" /> : null}
        {notice ? <Alert title={notice} variant="success" /> : null}

        {report ? (
          <Alert
            description={`当前版本 v${report.kb_version}（累计修改 ${report.revision_count} 次）· 共 ${report.doc_count} 篇文档 / ${report.total_chunks} 个片段 · 用时 ${report.elapsed} 秒`}
            title={`入库完成：新增 ${report.chunks_added} 段，清理替换 ${report.chunks_replaced} 个旧片段`}
            variant="success"
          />
        ) : null}

        <Button
          className="w-full"
          disabled={!trimmedKbName || pendingFiles.length === 0 || loading}
          onClick={() => {
            void handle.ingest();
          }}
          size="lg"
        >
          {loading ? (
            <>
              <Loader2 className="size-4 animate-spin" aria-hidden />
              正在入库…
            </>
          ) : current ? (
            `上传到「${current.name}」（升级至 v${current.kb_version + 1}）`
          ) : (
            `创建「${trimmedKbName || "新知识库"}」并建立索引`
          )}
        </Button>
      </div>
    </Sheet>
  );
}
