import {
  ArrowUp,
  Database,
  FileSearch,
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

const SUBAGENT_OPTIONS = [
  {
    name: "网络搜索助手",
    shortLabel: "联网搜索",
    description: "优先调用网络搜索助手检索互联网公开信息",
    icon: Globe
  },
  {
    name: "数据库查询助手",
    shortLabel: "业务数据库",
    description: "优先调用数据库查询助手查询 MySQL 药品/库存/销售数据",
    icon: Database
  },
  {
    name: "知识库助手",
    shortLabel: "RAG 知识库",
    description: "优先调用知识库助手检索企业内部文档",
    icon: FileSearch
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
  onUpload: (items: UploadedItem[]) => Promise<void> | void;
  promptHistory: string[];
  query: string;
  selectedAssistants: string[];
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
  onUpload,
  promptHistory,
  query,
  selectedAssistants,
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

              <span aria-hidden className="mx-1 h-4 w-px bg-border" />

              <div aria-label="指定优先使用的子助手" className="flex items-center gap-1" role="group">
                {SUBAGENT_OPTIONS.map((option) => {
                  const Icon = option.icon;
                  const active = selectedAssistants.includes(option.name);
                  return (
                    <Tooltip key={option.name}>
                      <TooltipTrigger asChild>
                        <Button
                          aria-label={`${option.name}${active ? "（已启用）" : ""}`}
                          aria-pressed={active}
                          className={cn(
                            active
                              ? "border border-accent/40 bg-accent-soft text-accent hover:bg-accent-soft hover:text-accent"
                              : "border border-transparent text-muted-foreground hover:text-foreground"
                          )}
                          disabled={isRunning}
                          onClick={() => onToggleAssistant(option.name)}
                          size="icon"
                          variant="ghost"
                        >
                          <Icon className="size-4" strokeWidth={1.75} aria-hidden />
                        </Button>
                      </TooltipTrigger>
                      <TooltipContent>
                        {option.shortLabel}：{option.description}
                        {active ? "（再次点击取消）" : ""}
                      </TooltipContent>
                    </Tooltip>
                  );
                })}
              </div>

              <span className="hidden pl-2 font-mono text-[11px] text-muted-foreground sm:inline">
                Enter 发送 · ↑ 历史提问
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
