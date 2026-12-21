import { ArrowUp, Loader2, Paperclip, Plus, Square } from "lucide-react";
import { useRef, type ChangeEvent, type KeyboardEvent, type ReactNode } from "react";
import { cn } from "../lib/utils";
import type { UploadedItem } from "../types";
import { Button } from "./ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "./ui/tooltip";

export interface ChatComposerProps {
  isCancelling: boolean;
  isRunning: boolean;
  isUploading: boolean;
  onNewSession: () => void;
  onCancel: () => void;
  onQueryChange: (value: string) => void;
  onSubmit: () => void;
  onUpload: (items: UploadedItem[]) => Promise<void> | void;
  query: string;
  stagedItems: UploadedItem[];
  uploadedItems: UploadedItem[];
  onStagedItemsChange: (items: UploadedItem[]) => void;
}

function uniqueUploadedItems(items: UploadedItem[]): UploadedItem[] {
  const names = new Set<string>();
  return items.filter((item) => {
    if (names.has(item.name)) {
      return false;
    }
    names.add(item.name);
    return true;
  });
}

export function ChatComposer({
  isCancelling,
  isRunning,
  isUploading,
  onCancel,
  onNewSession,
  onQueryChange,
  onStagedItemsChange,
  onSubmit,
  onUpload,
  query,
  stagedItems,
  uploadedItems
}: ChatComposerProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const canSubmit = query.trim().length > 0;

  const handle = {
    change(event: ChangeEvent<HTMLTextAreaElement>) {
      onQueryChange(event.target.value);
    },
    keyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        if (!isRunning && canSubmit) {
          onSubmit();
        }
      }
    },
    openFilePicker() {
      fileInputRef.current?.click();
    },
    filesSelected(event: ChangeEvent<HTMLInputElement>) {
      const files = event.target.files ? Array.from(event.target.files) : [];
      event.target.value = "";
      if (files.length === 0) {
        return;
      }
      const nextItems = uniqueUploadedItems(
        files.map((file, index) => ({
          uid: `${Date.now()}-${index}-${file.name}`,
          name: file.name,
          size: file.size || 0,
          raw: file
        }))
      );
      if (nextItems.length === 0) {
        return;
      }
      onStagedItemsChange(nextItems);
      void Promise.resolve(onUpload(nextItems)).finally(() => {
        onStagedItemsChange([]);
      });
    }
  };

  const uploadedPills: ReactNode[] = [];
  for (const item of uploadedItems) {
    uploadedPills.push(
      <span
        className="inline-flex max-w-[220px] items-center gap-1.5 rounded-md border border-border bg-surface px-2.5 py-1 text-xs text-foreground"
        key={`${item.uid}-${item.name}`}
      >
        <Paperclip className="size-3 shrink-0 text-muted-foreground" strokeWidth={1.75} aria-hidden />
        <span className="truncate">{item.name}</span>
      </span>
    );
  }

  const stagedPills: ReactNode[] = [];
  for (const item of stagedItems) {
    stagedPills.push(
      <span
        className="inline-flex max-w-[220px] items-center gap-1.5 rounded-md border border-accent/30 bg-accent-soft px-2.5 py-1 text-xs text-accent"
        key={item.uid}
      >
        <Loader2 className="size-3 shrink-0 animate-spin" strokeWidth={2} aria-hidden />
        <span className="truncate">{item.name}</span>
      </span>
    );
  }

  return (
    <section
      aria-label="发送研搜任务"
      className="shrink-0 border-t border-border/70 bg-background/95 px-4 pt-3 pb-4 backdrop-blur-xs sm:px-6"
    >
      <div className="mx-auto max-w-3xl space-y-2">
        {uploadedPills.length > 0 || stagedPills.length > 0 ? (
          <div className="flex flex-wrap items-center gap-1.5" aria-label="会话附件">
            {uploadedPills}
            {stagedPills}
            {isUploading ? (
              <span className="text-xs text-muted-foreground">附着中…</span>
            ) : null}
          </div>
        ) : null}

        <div
          className={cn(
            "rounded-xl border border-input bg-surface-elevated shadow-xs transition-colors focus-within:border-ring focus-within:ring-2 focus-within:ring-ring/15"
          )}
        >
          <textarea
            aria-label="研搜任务"
            className="block max-h-44 min-h-[72px] w-full resize-none bg-transparent px-4 pt-3.5 pb-2 text-sm leading-relaxed text-foreground placeholder:text-muted-foreground/80 focus:outline-hidden disabled:cursor-not-allowed disabled:opacity-60"
            disabled={isRunning}
            onChange={handle.change}
            onKeyDown={handle.keyDown}
            placeholder="输入研究目标，或上传资料开始分析…"
            rows={2}
            value={query}
          />

          <input
            className="hidden"
            multiple
            onChange={handle.filesSelected}
            ref={fileInputRef}
            type="file"
          />

          <div className="flex items-center justify-between gap-2 px-3 pb-2.5">
            <div className="flex items-center gap-1">
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    aria-label="新建会话"
                    onClick={onNewSession}
                    size="icon"
                    variant="ghost"
                  >
                    <Plus className="size-4" strokeWidth={1.75} aria-hidden />
                  </Button>
                </TooltipTrigger>
                <TooltipContent>新建会话</TooltipContent>
              </Tooltip>

              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    aria-label="选择附件"
                    disabled={isRunning || isUploading}
                    onClick={handle.openFilePicker}
                    size="icon"
                    variant="ghost"
                  >
                    <Paperclip className="size-4" strokeWidth={1.75} aria-hidden />
                  </Button>
                </TooltipTrigger>
                <TooltipContent>上传会话附件（支持多选）</TooltipContent>
              </Tooltip>

              <span className="hidden pl-2 font-mono text-[11px] text-muted-foreground sm:inline">
                Enter 发送 · Shift + Enter 换行
              </span>
            </div>

            <Tooltip>
              <TooltipTrigger asChild>
                {isRunning ? (
                  <Button
                    aria-label="取消当前任务"
                    disabled={isCancelling}
                    onClick={onCancel}
                    size="icon"
                    variant="destructive"
                  >
                    {isCancelling ? (
                      <Loader2 className="size-4 animate-spin" aria-hidden />
                    ) : (
                      <Square className="size-3.5 fill-current" aria-hidden />
                    )}
                  </Button>
                ) : (
                  <Button
                    aria-label="发送任务"
                    disabled={!canSubmit}
                    onClick={onSubmit}
                    size="icon"
                  >
                    <ArrowUp className="size-4" strokeWidth={2} aria-hidden />
                  </Button>
                )}
              </TooltipTrigger>
              <TooltipContent>{isRunning ? "取消当前任务" : "发送任务"}</TooltipContent>
            </Tooltip>
          </div>
        </div>
      </div>
    </section>
  );
}
