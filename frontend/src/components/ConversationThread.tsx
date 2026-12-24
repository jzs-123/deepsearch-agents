import { PanelRightClose, PanelRightOpen, Sparkles } from "lucide-react";
import { motion } from "motion/react";
import { useEffect, useState, type ReactNode } from "react";
import type { ChatTurn } from "../types";
import { MarkdownRenderer } from "./MarkdownRenderer";
import { deriveTurnData, formatTime, getThinkingDuration } from "./ResearchArtifacts";
import { Alert } from "./ui/alert";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";

export interface ConversationThreadProps {
  activeInspectedTurnId?: string | null;
  onInspectTurn?: (turnId: string) => void;
  turns: ChatTurn[];
}

function ThinkingLoader({ durationLabel }: { durationLabel: string }) {
  return (
    <div
      aria-label="正在生成回复"
      aria-live="polite"
      className="rounded-lg border border-border bg-surface/80 p-4 space-y-3"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <span className="relative flex size-2.5">
            <span className="absolute inline-flex size-full animate-ping rounded-full bg-accent opacity-60" />
            <span className="relative inline-flex size-2.5 rounded-full bg-accent" />
          </span>
          <strong className="text-sm font-medium text-foreground">正在协同研搜</strong>
        </div>
        <span className="font-mono text-xs text-muted-foreground tabular-nums">
          已思考 {durationLabel}
        </span>
      </div>

      <div className="h-1 w-full overflow-hidden rounded-full bg-muted">
        <motion.div
          animate={{ x: ["-100%", "220%"] }}
          className="h-full w-1/3 rounded-full bg-accent"
          transition={{ duration: 1.5, ease: "easeInOut", repeat: Infinity }}
        />
      </div>

      <div className="flex items-center gap-2 text-xs text-muted-foreground">
        <span>理解问题</span>
        <span aria-hidden>·</span>
        <span>调度助手与工具</span>
        <span aria-hidden>·</span>
        <span>核验并汇总答案</span>
      </div>
    </div>
  );
}

interface AssistantMessageProps {
  isInspecting?: boolean;
  turn: ChatTurn;
  onInspect?: () => void;
}

function AssistantMessage({ isInspecting = false, onInspect, turn }: AssistantMessageProps) {
  const { events, isRunning, result, timestamp } = turn;
  const [now, setNow] = useState(Date.now());

  useEffect(() => {
    if (!isRunning) {
      return;
    }
    const timer = window.setInterval(() => {
      setNow(Date.now());
    }, 1000);
    return () => window.clearInterval(timer);
  }, [isRunning]);

  const durationLabel = getThinkingDuration(events, timestamp, isRunning, now);
  const derived = deriveTurnData(turn);
  const syncLabel = isRunning
    ? `生成中 · ${durationLabel}`
    : derived.isCancelled
      ? `已取消 · ${durationLabel}`
      : derived.isFailed
        ? `已失败 · ${durationLabel}`
        : `已完成 · ${durationLabel}`;
  const statusBadgeVariant = isRunning
    ? "accent"
    : derived.isCancelled
      ? "outline"
      : derived.isFailed
        ? "destructive"
        : "secondary";

  const warningNodes: ReactNode[] = [];
  for (let index = 0; index < derived.warnings.length; index += 1) {
    warningNodes.push(<li key={index}>{derived.warnings[index]}</li>);
  }

  return (
    <motion.article
      animate={{ opacity: 1, y: 0 }}
      className="flex items-start gap-3"
      initial={{ opacity: 0, y: 6 }}
      transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
    >
      <div
        aria-label="DeepSearch Agents"
        className="mt-0.5 flex size-7 shrink-0 items-center justify-center rounded-md border border-border bg-primary text-primary-foreground"
      >
        <Sparkles className="size-3.5" strokeWidth={1.9} aria-hidden />
      </div>

      <div className="min-w-0 flex-1 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold text-foreground">DeepSearch Agents</span>
            <Badge variant={statusBadgeVariant}>
              {syncLabel}
            </Badge>
          </div>

          {onInspect ? (
            <Button
              aria-pressed={isInspecting}
              onClick={onInspect}
              size="sm"
              variant={isInspecting ? "secondary" : "ghost"}
            >
              {isInspecting ? (
                <PanelRightClose className="size-3.5" strokeWidth={1.75} aria-hidden />
              ) : (
                <PanelRightOpen className="size-3.5" strokeWidth={1.75} aria-hidden />
              )}
              <span className="text-xs">{isInspecting ? "收起对照" : "右侧对照"}</span>
            </Button>
          ) : null}
        </div>

        {/* 结果告警说明 */}
        {warningNodes.length > 0 ? (
          <Alert
            title={derived.output?.status === "partial" ? "部分结果，仍有待核实事项" : "结果说明"}
            variant="warning"
          >
            <ul className="list-disc space-y-0.5 pl-4 text-xs text-muted-foreground">{warningNodes}</ul>
          </Alert>
        ) : null}

        {/* 核心研搜回答 */}
        {result ? (
          <div className="rounded-xl border border-border bg-background px-5 py-4 shadow-2xs">
            <MarkdownRenderer content={result} />
          </div>
        ) : isRunning ? (
          <ThinkingLoader durationLabel={durationLabel} />
        ) : (
          <div className="rounded-lg border border-dashed border-border px-4 py-4 text-xs text-muted-foreground">
            任务完成后会在这里显示最终回复。
          </div>
        )}
      </div>
    </motion.article>
  );
}

export function ConversationThread({
  activeInspectedTurnId = null,
  onInspectTurn,
  turns
}: ConversationThreadProps) {
  if (turns.length === 0) {
    return (
      <div className="flex min-h-full items-center justify-center px-4 py-10 sm:px-6">
        <motion.div
          animate={{ opacity: 1, y: 0 }}
          className="w-full max-w-2xl space-y-3 text-center"
          initial={{ opacity: 0, y: 10 }}
          transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
        >
          <span className="inline-flex items-center gap-1.5 rounded-full border border-border bg-surface px-3 py-1 font-mono text-[11px] tracking-wider text-muted-foreground uppercase">
            <span className="size-1.5 rounded-full bg-accent" />
            START A RESEARCH RUN
          </span>
          <h2 className="text-2xl font-semibold tracking-tight text-foreground sm:text-3xl text-balance">
            一个问题，调动整支研究团队
          </h2>
          <p className="mx-auto max-w-xl text-sm leading-relaxed text-muted-foreground text-pretty">
            描述研究目标，或在下方按需勾选检索与交付能力。主智能体会自动规划执行路径，并将过程、依据与交付物沉淀在右侧对照面板中。
          </p>
        </motion.div>
      </div>
    );
  }

  const turnNodes: ReactNode[] = [];
  for (const turn of turns) {
    turnNodes.push(
      <div className="space-y-5" key={turn.id}>
        {/* 用户提问气泡 */}
        <article className="flex justify-end">
          <div className="max-w-[85%] rounded-2xl rounded-tr-sm border border-border bg-muted/75 px-4 py-3 text-foreground sm:max-w-[75%]">
            <div className="mb-1 flex items-center justify-end gap-2 font-mono text-[11px] text-muted-foreground">
              <span>你</span>
              <time className="tabular-nums" dateTime={turn.timestamp}>
                {formatTime(turn.timestamp)}
              </time>
            </div>
            <p className="text-sm leading-relaxed whitespace-pre-wrap">{turn.content}</p>
          </div>
        </article>

        {/* AI 研搜回复 */}
        <AssistantMessage
          isInspecting={activeInspectedTurnId === turn.id}
          onInspect={onInspectTurn ? () => onInspectTurn(turn.id) : undefined}
          turn={turn}
        />
      </div>
    );
  }

  return (
    <div aria-label="聊天消息流" className="mx-auto max-w-3xl space-y-10 px-4 py-6 sm:px-6">
      {turnNodes}
    </div>
  );
}
