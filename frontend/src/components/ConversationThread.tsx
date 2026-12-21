import {
  ArrowUpRight,
  BookOpenCheck,
  Database,
  FileCode2,
  FileSearch,
  FileText,
  FolderOutput,
  GitBranch,
  Globe,
  PanelRightOpen,
  ShieldCheck
} from "lucide-react";
import { motion } from "motion/react";
import { useEffect, useState, type ReactNode } from "react";
import type { ChatTurn } from "../types";
import { MarkdownRenderer } from "./MarkdownRenderer";
import {
  AllSourcesView,
  ArtifactShelf,
  ClaimsListView,
  deriveTurnData,
  formatTime,
  getThinkingDuration,
  RagSourceTracesView,
  ThinkingTimeline
} from "./ResearchArtifacts";
import { Alert } from "./ui/alert";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import { Disclosure } from "./ui/collapsible";

export interface ConversationThreadProps {
  onUseExample: (prompt: string) => void;
  onInspectTurn?: (turnId: string) => void;
  turns: ChatTurn[];
}

const TASK_EXAMPLES = [
  {
    tool: "网络搜索",
    title: "联网趋势研判",
    prompt:
      "请使用网络搜索工具，检索 2026 年跨境电商 AI 客服趋势，列出 5 条关键变化，并附上来源链接。",
    icon: Globe
  },
  {
    tool: "业务数据库",
    title: "药品库存排查",
    prompt:
      "请使用数据库查询工具，查询库存大于 100 的药品，按库存量升序列出药品名称、批次号、仓库位置和过期日期。",
    icon: Database
  },
  {
    tool: "自研 RAG 知识库",
    title: "内部文档问答",
    prompt:
      "请使用知识库助手，查询公司内部白皮书中关于品类策略的内容，并整理成三条可执行建议。",
    icon: FileSearch
  },
  {
    tool: "附件分析",
    title: "上传文件分析",
    prompt:
      "请使用文件读取工具，读取我上传的文件，提炼核心观点、风险点和待补充信息，并给出下一步分析计划。",
    icon: FileText
  },
  {
    tool: "报告交付",
    title: "生成 Markdown / PDF",
    prompt:
      "请使用 Markdown 文档生成工具和 Markdown 转 PDF 工具，基于本次调研结果生成一份 Markdown 报告，并转换成 PDF 保存到当前工作目录。",
    icon: FileCode2
  }
];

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
  turn: ChatTurn;
  onInspect?: () => void;
}

function AssistantMessage({ onInspect, turn }: AssistantMessageProps) {
  const { events, files, isRunning, result, timestamp } = turn;
  const [now, setNow] = useState(Date.now());
  const [timelineOpen, setTimelineOpen] = useState(isRunning);
  const [ragOpen, setRagOpen] = useState(true);
  const [claimsOpen, setClaimsOpen] = useState(false);
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const [filesOpen, setFilesOpen] = useState(files.length > 0);

  useEffect(() => {
    if (!isRunning) {
      return;
    }
    const timer = window.setInterval(() => {
      setNow(Date.now());
    }, 1000);
    return () => window.clearInterval(timer);
  }, [isRunning]);

  useEffect(() => {
    if (files.length > 0) {
      setFilesOpen(true);
    }
  }, [files.length]);

  const durationLabel = getThinkingDuration(events, timestamp, isRunning, now);
  const derived = deriveTurnData(turn);
  const syncLabel = isRunning
    ? `生成中 · ${durationLabel}`
    : `${derived.isCancelled ? "已取消" : "已完成"} · ${durationLabel}`;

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
      <div className="mt-0.5 flex size-7 shrink-0 items-center justify-center rounded-md border border-border bg-primary font-mono text-[11px] font-bold text-primary-foreground">
        AI
      </div>

      <div className="min-w-0 flex-1 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold text-foreground">DeepSearch Agents</span>
            <Badge variant={isRunning ? "accent" : derived.isCancelled ? "outline" : "secondary"}>
              {syncLabel}
            </Badge>
          </div>

          {onInspect ? (
            <Button onClick={onInspect} size="sm" variant="ghost">
              <PanelRightOpen className="size-3.5" strokeWidth={1.75} aria-hidden />
              <span className="text-xs">右侧对照</span>
            </Button>
          ) : null}
        </div>

        {/* 深度研搜过程 */}
        <Disclosure
          badge={`${events.length} 步`}
          icon={<GitBranch className="size-3.5 text-muted-foreground" strokeWidth={1.75} aria-hidden />}
          onOpenChange={setTimelineOpen}
          open={timelineOpen}
          title="深度研搜过程"
        >
          <ThinkingTimeline events={events} />
        </Disclosure>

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

        {/* RAG 检索依据 */}
        {derived.ragTraces.length > 0 ? (
          <Disclosure
            badge={`${derived.ragSourceCount} 条`}
            icon={<FileSearch className="size-3.5 text-muted-foreground" strokeWidth={1.75} aria-hidden />}
            onOpenChange={setRagOpen}
            open={ragOpen}
            title="检索依据"
          >
            <RagSourceTracesView traces={derived.ragTraces} />
          </Disclosure>
        ) : null}

        {/* 事实核验与来源冲突 */}
        {derived.claims.length > 0 ? (
          <Disclosure
            badge={`${derived.claims.length} 项`}
            icon={<ShieldCheck className="size-3.5 text-muted-foreground" strokeWidth={1.75} aria-hidden />}
            onOpenChange={setClaimsOpen}
            open={claimsOpen}
            title="事实核验与来源冲突"
          >
            <ClaimsListView claims={derived.claims} />
          </Disclosure>
        ) : null}

        {/* 全部引用依据 */}
        {derived.sources.length > 0 ? (
          <Disclosure
            badge={`${derived.sources.length} 条`}
            icon={<BookOpenCheck className="size-3.5 text-muted-foreground" strokeWidth={1.75} aria-hidden />}
            onOpenChange={setSourcesOpen}
            open={sourcesOpen}
            title="全部引用依据"
          >
            <AllSourcesView sources={derived.sources} />
          </Disclosure>
        ) : null}

        {/* 输出文件 */}
        <Disclosure
          badge={`${files.length} 个`}
          icon={<FolderOutput className="size-3.5 text-muted-foreground" strokeWidth={1.75} aria-hidden />}
          onOpenChange={setFilesOpen}
          open={filesOpen}
          title="输出文件"
        >
          <ArtifactShelf files={files} />
        </Disclosure>
      </div>
    </motion.article>
  );
}

export function ConversationThread({
  onInspectTurn,
  onUseExample,
  turns
}: ConversationThreadProps) {
  if (turns.length === 0) {
    const exampleCards: ReactNode[] = [];
    for (const example of TASK_EXAMPLES) {
      const Icon = example.icon;
      exampleCards.push(
        <button
          className="group flex flex-col justify-between gap-2.5 rounded-xl border border-border bg-surface/65 p-4 text-left transition-colors hover:border-border-strong hover:bg-surface focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring/40"
          key={example.tool}
          onClick={() => onUseExample(example.prompt)}
          type="button"
        >
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-muted-foreground">
              <Icon className="size-3.5 text-foreground" strokeWidth={1.75} aria-hidden />
              {example.tool}
            </span>
            <ArrowUpRight
              className="size-3.5 text-muted-foreground/60 transition-transform duration-150 group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-accent"
              strokeWidth={1.75}
              aria-hidden
            />
          </div>
          <div className="space-y-1">
            <strong className="block text-sm font-semibold text-foreground">{example.title}</strong>
            <p className="line-clamp-2 text-xs leading-relaxed text-muted-foreground">
              {example.prompt}
            </p>
          </div>
        </button>
      );
    }

    return (
      <div className="flex min-h-full items-center justify-center px-4 py-10 sm:px-6">
        <motion.div
          animate={{ opacity: 1, y: 0 }}
          className="w-full max-w-3xl space-y-8"
          initial={{ opacity: 0, y: 10 }}
          transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
        >
          <div className="space-y-3 text-center">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-border bg-surface px-3 py-1 font-mono text-[11px] tracking-wider text-muted-foreground uppercase">
              <span className="size-1.5 rounded-full bg-accent" />
              START A RESEARCH RUN
            </span>
            <h2 className="text-2xl font-semibold tracking-tight text-foreground sm:text-3xl text-balance">
              一个问题，调动整支研究团队
            </h2>
            <p className="mx-auto max-w-xl text-sm leading-relaxed text-muted-foreground text-pretty">
              描述研究目标即可。主智能体会自动规划检索路径、并行调度工具，并将过程、证据链与可下载交付物沉淀在这里。
            </p>
          </div>

          <div
            aria-label="研搜任务示例"
            className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3"
          >
            {exampleCards}
          </div>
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
