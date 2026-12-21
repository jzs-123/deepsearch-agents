import {
  Database,
  FileText,
  Loader2,
  UploadCloud,
  X
} from "lucide-react";
import { useEffect, useRef, useState, type ChangeEvent, type DragEvent, type ReactNode } from "react";
import { ingestKnowledgeBase, listKnowledgeBases } from "../lib/api";
import { cn } from "../lib/utils";
import type { IngestReport, KnowledgeBaseSummary } from "../types";
import { Alert } from "./ui/alert";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import { Input } from "./ui/input";
import { Sheet } from "./ui/sheet";

export interface KnowledgeBaseManagerProps {
  open: boolean;
  onClose: () => void;
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

export function KnowledgeBaseManager({ onClose, open }: KnowledgeBaseManagerProps) {
  const [bases, setBases] = useState<KnowledgeBaseSummary[]>([]);
  const [kbName, setKbName] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [documentKey, setDocumentKey] = useState("");
  const [revisionId, setRevisionId] = useState("");
  const [effectiveFrom, setEffectiveFrom] = useState("");
  const [loading, setLoading] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [error, setError] = useState("");
  const [report, setReport] = useState<IngestReport | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  async function refresh() {
    try {
      const response = await listKnowledgeBases();
      setBases(response.knowledge_bases);
      setKbName((current) => current || response.default_kb);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "知识库列表加载失败");
    }
  }

  useEffect(() => {
    if (open) {
      setError("");
      void refresh();
    }
  }, [open]);

  function appendFiles(incoming: FileList | File[]) {
    const next = Array.from(incoming);
    if (next.length === 0) {
      return;
    }
    setFiles((prev) => {
      const seen = new Set(prev.map((item) => `${item.name}-${item.size}`));
      const merged = [...prev];
      for (const file of next) {
        const key = `${file.name}-${file.size}`;
        if (!seen.has(key)) {
          seen.add(key);
          merged.push(file);
        }
      }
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
    },
    pickExistingKb(name: string) {
      setKbName(name);
    },
    triggerFilePicker() {
      fileInputRef.current?.click();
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
    removeFile(index: number) {
      setFiles((prev) => prev.filter((_, i) => i !== index));
    },
    documentKeyChange(event: ChangeEvent<HTMLInputElement>) {
      setDocumentKey(event.target.value);
    },
    revisionIdChange(event: ChangeEvent<HTMLInputElement>) {
      setRevisionId(event.target.value);
    },
    effectiveFromChange(event: ChangeEvent<HTMLInputElement>) {
      setEffectiveFrom(event.target.value);
    },
    async ingest() {
      if (!kbName.trim() || files.length === 0) {
        setError("请填写知识库名称并选择文件");
        return;
      }
      setLoading(true);
      setError("");
      setReport(null);
      try {
        const response = await ingestKnowledgeBase({
          kbName: kbName.trim(),
          files,
          documentKey: files.length === 1 ? documentKey.trim() : "",
          revisionId: files.length === 1 ? revisionId.trim() : "",
          effectiveFrom: files.length === 1 ? effectiveFrom.trim() : ""
        });
        setReport(response.report);
        setFiles([]);
        await refresh();
      } catch (reason) {
        setError(reason instanceof Error ? reason.message : "入库失败");
      } finally {
        setLoading(false);
      }
    }
  };

  const current = bases.find((item) => item.name === kbName.trim());

  const kbChips: ReactNode[] = [];
  for (const base of bases) {
    const active = base.name === kbName.trim();
    kbChips.push(
      <button
        className={cn(
          "inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-xs transition-colors",
          active
            ? "border-foreground bg-foreground text-background"
            : "border-border bg-surface text-muted-foreground hover:border-border-strong hover:text-foreground"
        )}
        key={base.name}
        onClick={() => handle.pickExistingKb(base.name)}
        type="button"
      >
        <Database className="size-3" strokeWidth={1.75} aria-hidden />
        <span>{base.name}</span>
        <span className="font-mono text-[10px] opacity-70 tabular-nums">{base.chunk_count}</span>
      </button>
    );
  }

  const fileRows: ReactNode[] = [];
  for (let idx = 0; idx < files.length; idx += 1) {
    const file = files[idx];
    fileRows.push(
      <li
        className="flex items-center justify-between gap-2 rounded-md border border-border bg-surface px-3 py-2 text-xs"
        key={`${file.name}-${file.size}-${idx}`}
      >
        <span className="flex min-w-0 items-center gap-2">
          <FileText className="size-3.5 shrink-0 text-muted-foreground" strokeWidth={1.75} aria-hidden />
          <span className="truncate font-medium text-foreground">{file.name}</span>
        </span>
        <span className="flex shrink-0 items-center gap-2">
          <span className="font-mono text-[11px] text-muted-foreground tabular-nums">
            {formatFileSize(file.size)}
          </span>
          <button
            aria-label={`移除 ${file.name}`}
            className="inline-flex size-5 items-center justify-center rounded text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
            disabled={loading}
            onClick={() => handle.removeFile(idx)}
            type="button"
          >
            <X className="size-3.5" strokeWidth={1.75} aria-hidden />
          </button>
        </span>
      </li>
    );
  }

  return (
    <Sheet
      description="上传后立即切块并建立索引。同一文件名作为同一逻辑文档，新内容自动替换旧版本。"
      onOpenChange={handle.openChange}
      open={open}
      side="left"
      title="知识库管理"
    >
      <div className="space-y-5">
        <div className="space-y-2">
          <label className="text-xs font-medium text-foreground" htmlFor="kb-name-input">
            知识库名称 <span className="text-destructive">*</span>
          </label>
          <Input
            id="kb-name-input"
            list="kb-existing-list"
            onChange={handle.kbNameChange}
            placeholder="选择已有知识库，或输入新名称"
            value={kbName}
          />
          <datalist id="kb-existing-list">
            {bases.map((item) => (
              <option key={item.name} value={item.name} />
            ))}
          </datalist>
          {kbChips.length > 0 ? <div className="flex flex-wrap gap-1.5 pt-1">{kbChips}</div> : null}
        </div>

        {current ? (
          <div className="rounded-lg border border-border bg-surface p-3.5 space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-sm font-semibold text-foreground tabular-nums">
                {current.chunk_count.toLocaleString()} 个片段
              </span>
              <Badge variant="outline">{current.backend || "numpy"}</Badge>
            </div>
            <p className="font-mono text-[11px] text-muted-foreground truncate">
              {current.embedding || "尚未初始化向量模型"}
            </p>
            {current.recommendation ? (
              <p className="text-xs leading-relaxed text-muted-foreground">{current.recommendation}</p>
            ) : null}
          </div>
        ) : null}

        <div className="space-y-2">
          <span className="text-xs font-medium text-foreground">上传文档</span>
          <input
            className="hidden"
            multiple
            onChange={handle.fileInputChange}
            ref={fileInputRef}
            type="file"
          />
          <div
            className={cn(
              "flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed px-4 py-7 text-center transition-colors",
              isDragging
                ? "border-accent bg-accent-soft/60"
                : "border-border-strong bg-surface/60 hover:border-foreground/40 hover:bg-surface"
            )}
            onClick={handle.triggerFilePicker}
            onDragLeave={handle.dragLeave}
            onDragOver={handle.dragOver}
            onDrop={handle.drop}
            role="button"
            tabIndex={0}
            onKeyDown={(event) => {
              if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                handle.triggerFilePicker();
              }
            }}
          >
            <div className="mb-2.5 flex size-9 items-center justify-center rounded-md border border-border bg-background text-foreground shadow-2xs">
              <UploadCloud className="size-4" strokeWidth={1.75} aria-hidden />
            </div>
            <p className="text-sm font-medium text-foreground">
              点击或拖入 PDF、Word、Markdown、文本、CSV 或图片
            </p>
            <p className="mt-1 text-xs text-muted-foreground">单文件上限 50MB，可一次选择多个文件</p>
          </div>

          {fileRows.length > 0 ? (
            <ul className="space-y-1.5 pt-1" role="list">
              {fileRows}
            </ul>
          ) : null}
        </div>

        {files.length === 1 ? (
          <div className="space-y-3 rounded-lg border border-border bg-surface/60 p-3.5">
            <div className="font-mono text-[11px] font-medium tracking-wider text-muted-foreground uppercase">
              版本与有效期元数据（可选）
            </div>
            <div className="space-y-1.5">
              <label className="text-xs font-medium text-foreground" htmlFor="kb-doc-key">
                逻辑文档标识
              </label>
              <Input
                id="kb-doc-key"
                onChange={handle.documentKeyChange}
                placeholder="例如 school/放学时间"
                value={documentKey}
              />
            </div>
            <div className="grid grid-cols-2 gap-2.5">
              <div className="space-y-1.5">
                <label className="text-xs font-medium text-foreground" htmlFor="kb-rev-id">
                  版本号
                </label>
                <Input
                  id="kb-rev-id"
                  onChange={handle.revisionIdChange}
                  placeholder="例如 2026-10-13"
                  value={revisionId}
                />
              </div>
              <div className="space-y-1.5">
                <label className="text-xs font-medium text-foreground" htmlFor="kb-effective">
                  生效日期
                </label>
                <Input
                  id="kb-effective"
                  onChange={handle.effectiveFromChange}
                  placeholder="例如 2026-10-13"
                  value={effectiveFrom}
                />
              </div>
            </div>
          </div>
        ) : null}

        {loading ? (
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs text-muted-foreground">
              <span>正在切块并建立向量索引…</span>
              <Loader2 className="size-3.5 animate-spin text-accent" aria-hidden />
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-muted">
              <div className="h-full w-2/3 animate-pulse rounded-full bg-accent" />
            </div>
          </div>
        ) : null}

        {error ? <Alert title={error} variant="destructive" /> : null}

        {report ? (
          <Alert
            description={`当前知识库共 ${report.total_chunks} 个片段，用时 ${report.elapsed} 秒`}
            title={`入库完成：新增 ${report.chunks_added} 个片段，替换 ${report.chunks_replaced} 个旧片段`}
            variant="success"
          />
        ) : null}

        <Button
          className="w-full"
          disabled={!kbName.trim() || files.length === 0 || loading}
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
          ) : (
            "上传并建立索引"
          )}
        </Button>
      </div>
    </Sheet>
  );
}
