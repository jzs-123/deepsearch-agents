import {
  AlertCircle,
  CheckCircle2,
  Clock,
  Download,
  ExternalLink,
  FileCode2,
  FileSearch,
  FileText,
  GitBranch,
  Square,
  Wrench
} from "lucide-react";
import { motion } from "motion/react";
import type { ReactNode } from "react";
import { getDownloadUrl } from "../lib/api";
import { cn } from "../lib/utils";
import type { AgentOutput, ChatTurn, MonitorMessage, OutputFile, RagSourceTrace } from "../types";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "./ui/tooltip";

export function formatTime(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return "--:--";
  }
  return date.toLocaleTimeString("zh-CN", {
    hour12: false,
    hour: "2-digit",
    minute: "2-digit"
  });
}

export function formatBytes(value: number): string {
  if (value < 1024) {
    return `${value} B`;
  }
  if (value < 1024 * 1024) {
    return `${(value / 1024).toFixed(1)} KB`;
  }
  return `${(value / 1024 / 1024).toFixed(1)} MB`;
}

function parseTime(value: string): number | null {
  const time = new Date(value).getTime();
  return Number.isNaN(time) ? null : time;
}

function formatDuration(value: number): string {
  const totalSeconds = Math.max(0, Math.floor(value / 1000));
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;
  const paddedMinutes = String(minutes).padStart(2, "0");
  const paddedSeconds = String(seconds).padStart(2, "0");
  return hours > 0 ? `${hours}:${paddedMinutes}:${paddedSeconds}` : `${paddedMinutes}:${paddedSeconds}`;
}

function getLastEventTime(events: MonitorMessage[], eventName?: string): number | null {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const event = events[index];
    if (!eventName || event.event === eventName) {
      return parseTime(event.timestamp);
    }
  }
  return null;
}

export function getThinkingDuration(
  events: MonitorMessage[],
  fallbackStart: string,
  isRunning: boolean,
  now: number
): string {
  const startedAt =
    (events[0] ? parseTime(events[0].timestamp) : null) ?? parseTime(fallbackStart) ?? now;
  const finishedAt =
    getLastEventTime(events, "task_result") ?? (!isRunning ? getLastEventTime(events) : null) ?? now;
  return formatDuration(finishedAt - startedAt);
}

export function isRagSourceTrace(value: unknown): value is RagSourceTrace {
  if (!value || typeof value !== "object") {
    return false;
  }
  const candidate = value as Partial<RagSourceTrace>;
  return typeof candidate.kb === "string" && Array.isArray(candidate.sources);
}

export interface TurnDerivedData {
  output?: Partial<AgentOutput>;
  warnings: string[];
  ragTraces: RagSourceTrace[];
  ragSourceCount: number;
  claims: NonNullable<AgentOutput["claims"]>;
  sources: AgentOutput["sources"];
  isCancelled: boolean;
  isFailed: boolean;
}

export function deriveTurnData(turn: Pick<ChatTurn, "events">): TurnDerivedData {
  const isCancelled = turn.events.some((event) => event.event === "task_cancelled");
  const lastStatusEvent = [...turn.events]
    .reverse()
    .find((event) => event.event === "task_status");
  const lastStatus =
    typeof lastStatusEvent?.data?.status === "string" ? lastStatusEvent.data.status : "";
  const output = [...turn.events]
    .reverse()
    .find((event) => event.event === "task_result")?.data.output as Partial<AgentOutput> | undefined;
  const hasErrorEvent = turn.events.some((event) => event.event === "error");
  const isFailed =
    !isCancelled &&
    (lastStatus === "failed" ||
      lastStatus === "interrupted" ||
      output?.status === "failed" ||
      (!output && hasErrorEvent));
  const warnings = Array.isArray(output?.warnings)
    ? output.warnings.filter((value): value is string => typeof value === "string")
    : [];
  const ragTraces: RagSourceTrace[] = [];
  for (const event of turn.events) {
    if (event.event === "rag_sources" && isRagSourceTrace(event.data)) {
      ragTraces.push(event.data);
    }
  }
  const ragSourceCount = ragTraces.reduce((total, trace) => total + trace.sources.length, 0);
  const claims = Array.isArray(output?.claims) ? output.claims : [];
  const sources = Array.isArray(output?.sources) ? output.sources : [];

  return {
    output,
    warnings,
    ragTraces,
    ragSourceCount,
    claims,
    sources,
    isCancelled,
    isFailed
  };
}

function EventGlyph({ event }: { event: string }) {
  if (event === "assistant_call") {
    return <GitBranch className="size-3.5 text-accent" strokeWidth={1.75} aria-hidden />;
  }
  if (event === "tool_start") {
    return <Wrench className="size-3.5 text-warning" strokeWidth={1.75} aria-hidden />;
  }
  if (event === "session_created" || event === "rag_sources") {
    return <FileSearch className="size-3.5 text-foreground" strokeWidth={1.75} aria-hidden />;
  }
  if (event === "task_result") {
    return <CheckCircle2 className="size-3.5 text-success" strokeWidth={1.75} aria-hidden />;
  }
  if (event === "task_cancelled") {
    return <Square className="size-3 text-muted-foreground" strokeWidth={2} aria-hidden />;
  }
  if (event === "error") {
    return <AlertCircle className="size-3.5 text-destructive" strokeWidth={1.75} aria-hidden />;
  }
  return <Clock className="size-3.5 text-muted-foreground" strokeWidth={1.75} aria-hidden />;
}

export function ThinkingTimeline({ events }: { events: MonitorMessage[] }) {
  if (events.length === 0) {
    return (
      <div className="flex items-center gap-2 py-2 text-xs text-muted-foreground">
        <Clock className="size-3.5" strokeWidth={1.75} aria-hidden />
        <span>等待后端推送执行事件…</span>
      </div>
    );
  }

  const rows: ReactNode[] = [];
  for (let index = 0; index < events.length; index += 1) {
    const event = events[index];
    const showArgs = event.event === "assistant_call" || event.event === "tool_start";
    rows.push(
      <motion.li
        animate={{ opacity: 1, y: 0 }}
        className="relative flex gap-2.5 pb-3 last:pb-0"
        initial={{ opacity: 0, y: 4 }}
        key={`${event.timestamp}-${event.seq ?? index}`}
        transition={{ duration: 0.16, ease: "easeOut" }}
      >
        {index < events.length - 1 ? (
          <span
            aria-hidden
            className="absolute top-6 bottom-0 left-[11px] w-px bg-border"
          />
        ) : null}
        <span className="relative z-10 flex size-6 shrink-0 items-center justify-center rounded-md border border-border bg-background">
          <EventGlyph event={event.event} />
        </span>
        <div className="min-w-0 flex-1 space-y-1 pt-0.5">
          <div className="flex items-center justify-between gap-2 font-mono text-[11px] text-muted-foreground">
            <span className="truncate">{event.event}</span>
            <time className="shrink-0 tabular-nums" dateTime={event.timestamp}>
              {formatTime(event.timestamp)}
            </time>
          </div>
          <p className="text-xs leading-relaxed text-foreground">{event.message}</p>
          {showArgs ? (
            <pre className="max-h-32 overflow-auto rounded-md border border-border bg-surface px-2.5 py-1.5 font-mono text-[11px] leading-relaxed text-muted-foreground">
              {JSON.stringify(event.data)}
            </pre>
          ) : null}
        </div>
      </motion.li>
    );
  }

  return (
    <ol className="max-h-80 overflow-y-auto pr-1" role="list">
      {rows}
    </ol>
  );
}

export function RagSourceTracesView({ traces }: { traces: RagSourceTrace[] }) {
  if (traces.length === 0) {
    return null;
  }

  const sections: ReactNode[] = [];
  for (let traceIndex = 0; traceIndex < traces.length; traceIndex += 1) {
    const trace = traces[traceIndex];
    const items: ReactNode[] = [];
    for (const source of trace.sources) {
      items.push(
        <li
          className="rounded-md border border-border bg-surface/70 p-2.5 space-y-1.5"
          key={`${source.source}-${source.chunk_index}-${source.rank}`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="min-w-0 flex items-center gap-1.5">
              <strong className="truncate text-xs font-medium text-foreground">
                {source.source} #{source.chunk_index}
              </strong>
              <span className="truncate text-[11px] text-muted-foreground">
                {source.heading || "无标题"}
              </span>
            </div>
            <Badge className="font-mono text-[10px]" variant="outline">
              {source.score.toFixed(3)}
            </Badge>
          </div>
          <p className="text-xs leading-relaxed text-muted-foreground whitespace-pre-wrap">
            {source.text}
          </p>
        </li>
      );
    }

    sections.push(
      <section
        className="space-y-2 border-b border-border pb-3 last:border-b-0 last:pb-0"
        key={`${trace.kb}-${trace.question}-${traceIndex}`}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <Badge variant="outline">{trace.kb}</Badge>
          <Badge variant={trace.grounded ? "success" : "warning"}>
            {trace.grounded ? "依据充分" : "低于拒答阈值"} · {trace.gate_score.toFixed(3)} /{" "}
            {trace.threshold.toFixed(3)}
          </Badge>
        </div>
        <p className="text-xs font-medium text-foreground">{trace.question}</p>
        <ol className="space-y-2" role="list">
          {items}
        </ol>
      </section>
    );
  }

  return <div className="space-y-3">{sections}</div>;
}

export function ClaimsListView({ claims }: { claims: NonNullable<AgentOutput["claims"]> }) {
  if (claims.length === 0) {
    return null;
  }

  const confidenceLabels: Record<string, string> = {
    high: "高置信",
    medium: "中置信",
    low: "低置信",
    unverified: "待核实"
  };

  const rows: ReactNode[] = [];
  for (let index = 0; index < claims.length; index += 1) {
    const claim = claims[index];
    const variant =
      claim.decision === "conflict"
        ? "destructive"
        : claim.decision === "superseded" || claim.confidence === "unverified"
          ? "warning"
          : claim.confidence === "high"
            ? "success"
            : "outline";

    rows.push(
      <li
        className="rounded-md border border-border bg-surface/70 p-2.5 space-y-1.5"
        key={claim.claim_id || index}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <strong className="text-xs font-semibold text-foreground">
            {claim.subject} / {claim.attribute}：{claim.value}
            {claim.unit}
          </strong>
          <Badge variant={variant}>
            {confidenceLabels[claim.confidence] || "待核实"}
            {claim.decision === "conflict"
              ? " · 来源冲突"
              : claim.decision === "superseded"
                ? " · 保留反证"
                : ""}
          </Badge>
        </div>
        {Array.isArray(claim.reasons) && claim.reasons.length > 0 ? (
          <p className="text-xs leading-relaxed text-muted-foreground">
            {claim.reasons.join("；")}
          </p>
        ) : null}
        {claim.evidence_ids.length > 0 ? (
          <div className="font-mono text-[11px] text-muted-foreground">
            依据：{claim.evidence_ids.join("、")}
          </div>
        ) : null}
      </li>
    );
  }

  return (
    <ul className="space-y-2" role="list">
      {rows}
    </ul>
  );
}

export function AllSourcesView({ sources }: { sources: AgentOutput["sources"] }) {
  if (sources.length === 0) {
    return null;
  }

  const cards: ReactNode[] = [];
  for (const source of sources) {
    const isHttp = /^(https?):\/\//i.test(source.uri);
    cards.push(
      <section
        className="rounded-md border border-border bg-surface/70 p-2.5 space-y-1.5"
        key={source.source_id}
      >
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0">
            <strong className="block truncate text-xs font-semibold text-foreground">
              {source.title || source.source_id}
            </strong>
            <div className="font-mono text-[11px] text-muted-foreground">
              {source.source_id} · {source.type}
            </div>
          </div>
          {isHttp ? (
            <a
              className="inline-flex shrink-0 items-center gap-1 text-xs font-medium text-accent hover:underline"
              href={source.uri}
              rel="noopener noreferrer"
              target="_blank"
            >
              查看原文
              <ExternalLink className="size-3" strokeWidth={1.75} aria-hidden />
            </a>
          ) : null}
        </div>
        {source.locator ? (
          <pre className="overflow-x-auto rounded bg-muted px-2 py-1 font-mono text-[11px] text-muted-foreground">
            {source.locator}
          </pre>
        ) : null}
        {source.excerpt ? (
          <blockquote className="border-l-2 border-border-strong pl-2.5 text-xs leading-relaxed text-muted-foreground">
            {source.excerpt}
          </blockquote>
        ) : null}
      </section>
    );
  }

  return <div className="space-y-2">{cards}</div>;
}

function FileGlyph({ name }: { name: string }) {
  if (name.endsWith(".md")) {
    return <FileCode2 className="size-4 text-foreground" strokeWidth={1.75} aria-hidden />;
  }
  return <FileText className="size-4 text-foreground" strokeWidth={1.75} aria-hidden />;
}

export function ArtifactShelf({ files }: { files: OutputFile[] }) {
  if (files.length === 0) {
    return (
      <div className="flex items-center gap-2 py-2 text-xs text-muted-foreground">
        <FileSearch className="size-3.5" strokeWidth={1.75} aria-hidden />
        <span>暂无输出文件</span>
      </div>
    );
  }

  const cards: ReactNode[] = [];
  for (const file of files) {
    cards.push(
      <div
        className="flex items-center justify-between gap-2.5 rounded-lg border border-border bg-surface/80 px-3 py-2.5 transition-colors hover:border-border-strong"
        key={file.path}
      >
        <div className="flex min-w-0 items-center gap-2.5">
          <span className="flex size-8 shrink-0 items-center justify-center rounded-md border border-border bg-background">
            <FileGlyph name={file.name} />
          </span>
          <div className="min-w-0">
            <strong className="block truncate text-xs font-medium text-foreground" title={file.name}>
              {file.name}
            </strong>
            <span className="block font-mono text-[11px] text-muted-foreground tabular-nums">
              {formatBytes(file.size)}
            </span>
          </div>
        </div>
        <Tooltip>
          <TooltipTrigger asChild>
            <Button asChild size="icon" variant="outline">
              <a aria-label={`下载 ${file.name}`} href={getDownloadUrl(file.path)}>
                <Download className="size-3.5" strokeWidth={1.75} aria-hidden />
              </a>
            </Button>
          </TooltipTrigger>
          <TooltipContent>下载文件</TooltipContent>
        </Tooltip>
      </div>
    );
  }

  return <div className={cn("grid gap-2 sm:grid-cols-2")}>{cards}</div>;
}
