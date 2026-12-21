import {
  CheckCircle2,
  Loader2,
  Moon,
  PanelLeft,
  PanelRight,
  Sun
} from "lucide-react";
import type { ThemeMode } from "../hooks/useTheme";
import { cn } from "../lib/utils";
import type { ConnectionState } from "../types";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "./ui/tooltip";

export interface TopbarProps {
  title: string;
  isRunning: boolean;
  connectionState: ConnectionState;
  sidebarOpen: boolean;
  inspectorOpen: boolean;
  inspectorCount: number;
  theme: ThemeMode;
  onToggleSidebar: () => void;
  onToggleInspector: () => void;
  onToggleTheme: () => void;
}

export function Topbar({
  connectionState,
  inspectorCount,
  inspectorOpen,
  isRunning,
  onToggleInspector,
  onToggleSidebar,
  onToggleTheme,
  sidebarOpen,
  theme,
  title
}: TopbarProps) {
  const connText =
    connectionState === "connected"
      ? "实时连接正常"
      : connectionState === "reconnecting"
        ? "正在重连…"
        : connectionState === "connecting"
          ? "连接中…"
          : "连接已断开";

  return (
    <header className="flex h-12 shrink-0 items-center justify-between gap-3 border-b border-border bg-background/90 px-3 backdrop-blur-xs sm:px-4">
      <div className="flex min-w-0 items-center gap-2">
        <Tooltip>
          <TooltipTrigger asChild>
            <Button
              aria-label={sidebarOpen ? "收起侧边栏" : "展开侧边栏"}
              onClick={onToggleSidebar}
              size="icon"
              variant="ghost"
            >
              <PanelLeft className="size-4" strokeWidth={1.75} aria-hidden />
            </Button>
          </TooltipTrigger>
          <TooltipContent>{sidebarOpen ? "收起侧边栏" : "展开侧边栏"}</TooltipContent>
        </Tooltip>

        <div className="min-w-0">
          <h1 className="truncate text-sm font-semibold tracking-tight text-foreground">
            {title || "把问题变成证据链"}
          </h1>
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-1.5">
        <Badge
          className="hidden sm:inline-flex"
          title={connText}
          variant={isRunning ? "accent" : "outline"}
        >
          {isRunning ? (
            <Loader2 className="size-3 animate-spin" strokeWidth={2} aria-hidden />
          ) : (
            <CheckCircle2 className="size-3 text-success" strokeWidth={1.75} aria-hidden />
          )}
          {isRunning ? "研搜中" : "待命"}
        </Badge>

        <Tooltip>
          <TooltipTrigger asChild>
            <Button
              aria-label={inspectorOpen ? "关闭研搜检查器" : "打开研搜检查器"}
              className={cn(inspectorOpen && "bg-muted text-foreground")}
              onClick={onToggleInspector}
              size="sm"
              variant="ghost"
            >
              <PanelRight className="size-4" strokeWidth={1.75} aria-hidden />
              <span className="hidden md:inline">检查器</span>
              {inspectorCount > 0 ? (
                <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-[10px] text-foreground tabular-nums">
                  {inspectorCount}
                </span>
              ) : null}
            </Button>
          </TooltipTrigger>
          <TooltipContent>并排查看执行过程、检索依据与输出文件</TooltipContent>
        </Tooltip>

        <Tooltip>
          <TooltipTrigger asChild>
            <Button
              aria-label={theme === "dark" ? "切换到浅色模式" : "切换到深色模式"}
              onClick={onToggleTheme}
              size="icon"
              variant="ghost"
            >
              {theme === "dark" ? (
                <Sun className="size-4" strokeWidth={1.75} aria-hidden />
              ) : (
                <Moon className="size-4" strokeWidth={1.75} aria-hidden />
              )}
            </Button>
          </TooltipTrigger>
          <TooltipContent>{theme === "dark" ? "切换浅色模式" : "切换深色模式"}</TooltipContent>
        </Tooltip>
      </div>
    </header>
  );
}
