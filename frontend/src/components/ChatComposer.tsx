import {
  ArrowUp,
  Database,
  FileCode2,
  FileSearch,
  FileText,
  Globe,
  Loader2,
  Paperclip,
  Plus,
  Square
} from "lucide-react";
import { useRef, type ChangeEvent, type KeyboardEvent, type ReactNode } from "react";
import { cn } from "../lib/utils";
import type { UploadedItem } from "../types";
import { Button } from "./ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "./ui/tooltip";

const COMPOSER_CAPABILITY_OPTIONS = [
  {
    kind: "assistant" as const,
    id: "网络搜索助手",
    shortLabel: "联网搜索",
    description: "优先调用网络搜索助手检索互联网公开信息",
    icon: Globe
  },
  {
    kind: "assistant" as const,
    id: "数据库查询助手",
    shortLabel: "数据库",
    description: "优先调用数据库查询助手查询 MySQL 数据",
    icon: Database
  },
  {
    kind: "assistant" as const,
    id: "知识库助手",
    shortLabel: "知识库",
    description: "优先调用知识库助手检索知识库内部文档",
    icon: FileSearch
  },
  {
    kind: "capability" as const,
    id: "attachment_analysis",
    shortLabel: "附件分析",
    description: "优先精读已上传的会话附件并提炼核心观点与风险",
    icon: FileText
  },
  {
    kind: "capability" as const,
    id: "report_delivery",
    shortLabel: "生成报告",
    description: "研搜完成后自动生成 Markdown 与 PDF 交付文档",
    icon: FileCode2
  }
] as const;

export interface ChatComposerProps {
  isCancelling: boolean;
  isRunning: boolean;
  isUploading: boolean;
  onNewSession: () => void;
  onCancel: () => void;
  onQueryChange: (value: string) => void;
  onSubmit: () => void;
  onToggleAssistant: (assistantName: string) => void;
  onToggleCapability: (capabilityId: string) => void;
  onUpload: (items: UploadedItem[]) => Promise<void> | void;
  promptHistory: string[];
  query: string;
  selectedAssistants: string[];
  selectedCapabilities: string[];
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
  onToggleAssistant,
  onToggleCapability,
  onUpload,
  promptHistory,
  query,
  selectedAssistants,
  selectedCapabilities,
  stagedItems,
  uploadedItems
}: ChatComposerProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const historyIndexRef = useRef<number>(-1);
  const draftQueryRef = useRef<string>("");
  const atHistoryCursorRef = useRef<boolean>(false);
  const canSubmit = query.trim().length > 0;

  const applyHistoryText = (nextText: string) => {
    onQueryChange(nextText);
    atHistoryCursorRef.current = true;
    window.requestAnimationFrame(() => {
      const textarea = textareaRef.current;
      if (textarea) {
        const end = nextText.length;
        textarea.setSelectionRange(end, end);
      }
    });
  };

  const handle = {
    change(event: ChangeEvent<HTMLTextAreaElement>) {
      historyIndexRef.current = -1;
      atHistoryCursorRef.current = false;
      onQueryChange(event.target.value);
    },
    keyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
      if (event.nativeEvent.isComposing) {
        return;
      }

      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        if (!isRunning && canSubmit) {
          historyIndexRef.current = -1;
          draftQueryRef.current = "";
          atHistoryCursorRef.current = false;
          onSubmit();
        }
        return;
      }

      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) {
        return;
      }

      if (event.key === "ArrowUp") {
        if (promptHistory.length === 0) {
          return;
        }
        const textarea = event.currentTarget;
        const selectionStart = textarea.selectionStart ?? 0;
        const selectionEnd = textarea.selectionEnd ?? 0;
        const collapsed = selectionStart === selectionEnd;

        if (historyIndexRef.current === -1) {
          if (query.trim().length > 0) {
            return;
          }
          event.preventDefault();
          draftQueryRef.current = query;
          const nextIndex = promptHistory.length - 1;
          historyIndexRef.current = nextIndex;
          applyHistoryText(promptHistory[nextIndex]);
          return;
        }

        const onFirstLine = query.lastIndexOf("\n", Math.max(0, selectionStart - 1)) === -1;
        const atAutoEnd = atHistoryCursorRef.current && collapsed && selectionStart === query.length;
        if (!onFirstLine && !atAutoEnd) {
          return;
        }

        event.preventDefault();
        const nextIndex = Math.max(0, historyIndexRef.current - 1);
        historyIndexRef.current = nextIndex;
        applyHistoryText(promptHistory[nextIndex]);
        return;
      }

      if (event.key === "ArrowDown" && historyIndexRef.current !== -1) {
        const textarea = event.currentTarget;
        const selectionEnd = textarea.selectionEnd ?? 0;
        const onLastLine = query.indexOf("\n", selectionEnd) === -1;
        if (!onLastLine) {
          return;
        }
        event.preventDefault();
        if (historyIndexRef.current >= promptHistory.length - 1) {
          historyIndexRef.current = -1;
          const restored = draftQueryRef.current;
          draftQueryRef.current = "";
          applyHistoryText(restored);
          atHistoryCursorRef.current = false;
        } else {
          const nextIndex = historyIndexRef.current + 1;
          historyIndexRef.current = nextIndex;
          applyHistoryText(promptHistory[nextIndex]);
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
            ref={textareaRef}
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

          <div className="flex flex-wrap items-center justify-between gap-2 px-3 pb-2.5">
            <div className="flex flex-wrap items-center gap-1">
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

              <span aria-hidden className="mx-1 h-4 w-px bg-border" />

              <div
                aria-label="可选研搜与交付能力"
                className="flex flex-wrap items-center gap-1.5"
                role="group"
              >
                {COMPOSER_CAPABILITY_OPTIONS.map((option) => {
                  const Icon = option.icon;
                  const active =
                    option.kind === "assistant"
                      ? selectedAssistants.includes(option.id)
                      : selectedCapabilities.includes(option.id);
                  const onClick = () => {
                    if (option.kind === "assistant") {
                      onToggleAssistant(option.id);
                    } else {
                      onToggleCapability(option.id);
                    }
                  };
                  return (
                    <Tooltip key={option.id}>
                      <TooltipTrigger asChild>
                        <button
                          aria-label={`${option.shortLabel}${active ? "（已启用）" : ""}`}
                          aria-pressed={active}
                          className={cn(
                            "inline-flex h-7 items-center gap-1.5 rounded-full border px-2.5 text-xs transition-colors focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring/40 disabled:pointer-events-none disabled:opacity-50",
                            active
                              ? "border-accent/40 bg-accent-soft font-medium text-accent"
                              : "border-border/80 bg-transparent text-muted-foreground hover:border-border-strong hover:bg-muted/60 hover:text-foreground"
                          )}
                          disabled={isRunning}
                          onClick={onClick}
                          type="button"
                        >
                          <Icon className="size-3.5 shrink-0" strokeWidth={1.75} aria-hidden />
                          <span>{option.shortLabel}</span>
                        </button>
                      </TooltipTrigger>
                      <TooltipContent>
                        {option.description}
                        {active ? "（再次点击取消）" : ""}
                      </TooltipContent>
                    </Tooltip>
                  );
                })}
              </div>
            </div>

            <div className="ml-auto flex items-center gap-2">
              <span className="hidden font-mono text-[11px] text-muted-foreground xl:inline">
                Enter 发送 · ↑ 历史
              </span>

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
      </div>
    </section>
  );
}
