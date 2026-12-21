import {
  Activity,
  Compass,
  Database,
  FileSearch,
  Globe,
  History,
  MessageSquare,
  Plus,
  Trash2,
  Wifi,
  WifiOff
} from "lucide-react";
import { motion } from "motion/react";
import type { ReactNode } from "react";
import { API_BASE_URL, WS_BASE_URL } from "../lib/config";
import { cn } from "../lib/utils";
import type { ConnectionState, SessionSummary } from "../types";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "./ui/popover";
import { Separator } from "./ui/separator";

export interface SessionStats {
  assistantEvents: number;
  toolEvents: number;
  errorEvents: number;
}

export interface SidebarProps {
  threadId: string;
  connectionState: ConnectionState;
  stats: SessionStats;
  sessionList: SessionSummary[];
  onNewSession: () => void;
  onOpenKnowledgeBase: () => void;
  onSelectSession: (threadId: string) => void;
  onDeleteSession: (threadId: string) => void;
}

function connectionLabel(state: ConnectionState): string {
  const labels: Record<ConnectionState, string> = {
    connecting: "连接中",
    connected: "已连接",
    reconnecting: "重连中",
    closed: "已关闭"
  };
  return labels[state];
}

export function Sidebar({
  connectionState,
  onDeleteSession,
  onNewSession,
  onOpenKnowledgeBase,
  onSelectSession,
  sessionList,
  stats,
  threadId
}: SidebarProps) {
  const online = connectionState === "connected";
  const shortId = threadId.slice(0, 8);

  const dotClass =
    connectionState === "connected"
      ? "bg-success"
      : connectionState === "closed"
        ? "bg-destructive"
        : "bg-warning animate-pulse";

  const historyNodes: ReactNode[] = [];
  for (const item of sessionList) {
    const active = item.thread_id === threadId;
    const label = item.title || item.thread_id.slice(0, 8);
    historyNodes.push(
      <li className="group relative" key={item.thread_id}>
        {active ? (
          <motion.span
            aria-hidden
            className="absolute top-1.5 bottom-1.5 left-0 w-0.5 rounded-full bg-accent"
            layoutId="active-thread-indicator"
            transition={{ type: "spring", stiffness: 420, damping: 34 }}
          />
        ) : null}
        <div
          className={cn(
            "flex items-center gap-1.5 rounded-md pr-1 pl-2.5 transition-colors",
            active
              ? "bg-muted text-foreground"
              : "text-muted-foreground hover:bg-muted/60 hover:text-foreground"
          )}
        >
          <button
            className="flex min-w-0 flex-1 items-center gap-2 py-2 text-left text-[13px] outline-hidden focus-visible:text-foreground"
            onClick={() => {
              if (!active) {
                onSelectSession(item.thread_id);
              }
            }}
            type="button"
          >
            <MessageSquare
              className={cn("size-3.5 shrink-0", active ? "text-accent" : "text-muted-foreground/70")}
              strokeWidth={1.75}
              aria-hidden
            />
            <span className={cn("truncate", active && "font-medium")}>{label}</span>
          </button>
          <button
            aria-label={`删除会话 ${label}`}
            className="inline-flex size-6 shrink-0 items-center justify-center rounded text-muted-foreground opacity-0 transition-opacity hover:bg-destructive-soft hover:text-destructive focus-visible:opacity-100 group-hover:opacity-100"
            onClick={() => onDeleteSession(item.thread_id)}
            type="button"
          >
            <Trash2 className="size-3.5" strokeWidth={1.75} aria-hidden />
          </button>
        </div>
      </li>
    );
  }

  return (
    <aside
      aria-label="会话与工作台导航"
      className="flex h-full flex-col bg-surface text-foreground select-none"
    >
      {/* 顶部品牌区 */}
      <div className="flex items-center gap-2.5 px-3.5 pt-3.5 pb-3">
        <div className="flex size-7 shrink-0 items-center justify-center rounded-md bg-primary text-primary-foreground">
          <Compass className="size-4" strokeWidth={1.9} aria-hidden />
        </div>
        <div className="min-w-0">
          <div className="truncate text-sm font-semibold tracking-tight text-foreground">深度研搜</div>
          <div className="truncate font-mono text-[10px] tracking-wider text-muted-foreground uppercase">
            DEEPSEARCH OS
          </div>
        </div>
      </div>

      {/* 高频主操作 */}
      <div className="space-y-1.5 px-3 pb-3">
        <Button className="w-full justify-start" onClick={onNewSession} size="default">
          <Plus className="size-4" strokeWidth={1.75} aria-hidden />
          新建研搜
        </Button>
        <Button
          className="w-full justify-start"
          onClick={onOpenKnowledgeBase}
          size="default"
          variant="outline"
        >
          <Database className="size-4 text-muted-foreground" strokeWidth={1.75} aria-hidden />
          知识库管理
        </Button>
      </div>

      <Separator />

      {/* 历史会话列表 */}
      <div className="flex min-h-0 flex-1 flex-col px-2.5 pt-3">
        <div className="mb-2 flex items-center justify-between px-1.5">
          <span className="inline-flex items-center gap-1.5 font-mono text-[11px] font-medium tracking-wider text-muted-foreground uppercase">
            <History className="size-3" strokeWidth={1.75} aria-hidden />
            最近研搜
          </span>
          <span className="font-mono text-[11px] text-muted-foreground tabular-nums">
            {sessionList.length}
          </span>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto pb-2">
          {historyNodes.length === 0 ? (
            <div className="rounded-md border border-dashed border-border px-3 py-6 text-center text-xs text-muted-foreground">
              暂无历史会话
            </div>
          ) : (
            <ul className="space-y-0.5" role="list">
              {historyNodes}
            </ul>
          )}
        </div>
      </div>

      <Separator />

      {/* 底部精简系统状态 + Popover 详情（保留全部系统脉搏/Agent网络/端点信息） */}
      <div className="p-2.5">
        <Popover>
          <PopoverTrigger asChild>
            <button
              className="flex w-full items-center justify-between gap-2 rounded-md border border-border bg-background px-2.5 py-2 text-left transition-colors hover:border-border-strong hover:bg-muted/40 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring/40"
              type="button"
            >
              <span className="flex min-w-0 items-center gap-2">
                <span className={cn("size-2 shrink-0 rounded-full", dotClass)} />
                <span className="min-w-0">
                  <span className="block truncate text-xs font-medium text-foreground">
                    {connectionLabel(connectionState)}
                  </span>
                  <span className="block truncate font-mono text-[10px] text-muted-foreground tabular-nums">
                    #{shortId}
                  </span>
                </span>
              </span>
              <span className="flex shrink-0 items-center gap-1.5 font-mono text-[11px] text-muted-foreground tabular-nums">
                <Activity className="size-3.5" strokeWidth={1.75} aria-hidden />
                {stats.toolEvents}
              </span>
            </button>
          </PopoverTrigger>
          <PopoverContent align="start" className="w-72 space-y-3.5" side="top">
            <div className="flex items-center justify-between">
              <span className="font-mono text-[11px] font-medium tracking-wider text-muted-foreground uppercase">
                SYSTEM PULSE
              </span>
              <Badge variant={online ? "success" : "warning"}>
                {online ? (
                  <Wifi className="size-3" strokeWidth={1.75} aria-hidden />
                ) : (
                  <WifiOff className="size-3" strokeWidth={1.75} aria-hidden />
                )}
                {connectionLabel(connectionState)}
              </Badge>
            </div>

            <div className="grid grid-cols-3 gap-2">
              <div className="rounded-md border border-border bg-surface p-2">
                <div className="text-[11px] text-muted-foreground">助手调度</div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-foreground tabular-nums">
                  {stats.assistantEvents}
                </div>
              </div>
              <div className="rounded-md border border-border bg-surface p-2">
                <div className="text-[11px] text-muted-foreground">工具调用</div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-foreground tabular-nums">
                  {stats.toolEvents}
                </div>
              </div>
              <div className="rounded-md border border-border bg-surface p-2">
                <div className="text-[11px] text-muted-foreground">异常</div>
                <div
                  className={cn(
                    "mt-0.5 font-mono text-sm font-semibold tabular-nums",
                    stats.errorEvents > 0 ? "text-destructive" : "text-foreground"
                  )}
                >
                  {stats.errorEvents}
                </div>
              </div>
            </div>

            <Separator />

            <div className="space-y-1.5">
              <div className="font-mono text-[11px] font-medium tracking-wider text-muted-foreground uppercase">
                AGENT NETWORK
              </div>
              <ul className="space-y-1 text-xs text-foreground" role="list">
                <li className="flex items-center gap-2">
                  <Globe className="size-3.5 text-muted-foreground" strokeWidth={1.75} aria-hidden />
                  网络搜索助手
                </li>
                <li className="flex items-center gap-2">
                  <Database className="size-3.5 text-muted-foreground" strokeWidth={1.75} aria-hidden />
                  数据库查询助手
                </li>
                <li className="flex items-center gap-2">
                  <FileSearch className="size-3.5 text-muted-foreground" strokeWidth={1.75} aria-hidden />
                  知识库助手（自研 RAG）
                </li>
              </ul>
            </div>

            <Separator />

            <div className="space-y-1">
              <div className="font-mono text-[11px] font-medium tracking-wider text-muted-foreground uppercase">
                ENDPOINTS · #{shortId}
              </div>
              <code className="block truncate rounded bg-muted px-2 py-1 font-mono text-[11px] text-muted-foreground">
                {API_BASE_URL}
              </code>
              <code className="block truncate rounded bg-muted px-2 py-1 font-mono text-[11px] text-muted-foreground">
                {WS_BASE_URL}
              </code>
            </div>
          </PopoverContent>
        </Popover>
      </div>
    </aside>
  );
}
