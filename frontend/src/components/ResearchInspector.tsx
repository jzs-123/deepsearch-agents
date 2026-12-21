import { BookOpenCheck, FileSearch, FolderOutput, GitBranch, X } from "lucide-react";
import type { ChatTurn } from "../types";
import {
  AllSourcesView,
  ArtifactShelf,
  ClaimsListView,
  deriveTurnData,
  RagSourceTracesView,
  ThinkingTimeline
} from "./ResearchArtifacts";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "./ui/tabs";

export interface ResearchInspectorProps {
  turn: ChatTurn | null;
  onClose: () => void;
}

export function ResearchInspector({ onClose, turn }: ResearchInspectorProps) {
  if (!turn) {
    return (
      <aside
        aria-label="研搜检查器"
        className="flex h-full flex-col bg-surface text-foreground"
      >
        <div className="flex h-12 shrink-0 items-center justify-between border-b border-border px-3.5">
          <span className="font-mono text-xs font-semibold tracking-wider text-muted-foreground uppercase">
            INSPECTOR
          </span>
          <Button aria-label="关闭检查器" onClick={onClose} size="icon-sm" variant="ghost">
            <X className="size-4" strokeWidth={1.75} aria-hidden />
          </Button>
        </div>
        <div className="flex flex-1 flex-col items-center justify-center gap-2 px-6 text-center text-xs text-muted-foreground">
          <FileSearch className="size-6 text-muted-foreground/60" strokeWidth={1.5} aria-hidden />
          <p className="font-medium text-foreground">暂无可检查的研搜轮次</p>
          <p className="leading-relaxed">发起一次研搜后，可在此并排对照执行轨迹、原文依据与交付文件。</p>
        </div>
      </aside>
    );
  }

  const derived = deriveTurnData(turn);
  const evidenceTotal = derived.ragSourceCount + derived.claims.length + derived.sources.length;

  return (
    <aside
      aria-label="研搜检查器"
      className="flex h-full flex-col bg-surface text-foreground"
    >
      <div className="flex h-12 shrink-0 items-center justify-between gap-2 border-b border-border px-3.5">
        <div className="min-w-0">
          <div className="font-mono text-[11px] font-semibold tracking-wider text-muted-foreground uppercase">
            RESEARCH INSPECTOR
          </div>
          <p className="truncate text-xs font-medium text-foreground" title={turn.content}>
            {turn.content}
          </p>
        </div>
        <Button aria-label="关闭检查器" onClick={onClose} size="icon-sm" variant="ghost">
          <X className="size-4" strokeWidth={1.75} aria-hidden />
        </Button>
      </div>

      <div className="flex min-h-0 flex-1 flex-col p-3">
        <Tabs className="flex min-h-0 flex-1 flex-col" defaultValue="process">
          <TabsList className="w-full shrink-0">
            <TabsTrigger value="process">
              <GitBranch className="size-3" strokeWidth={1.75} aria-hidden />
              过程
              <span className="font-mono text-[10px] opacity-75">{turn.events.length}</span>
            </TabsTrigger>
            <TabsTrigger value="evidence">
              <BookOpenCheck className="size-3" strokeWidth={1.75} aria-hidden />
              依据
              <span className="font-mono text-[10px] opacity-75">{evidenceTotal}</span>
            </TabsTrigger>
            <TabsTrigger value="files">
              <FolderOutput className="size-3" strokeWidth={1.75} aria-hidden />
              文件
              <span className="font-mono text-[10px] opacity-75">{turn.files.length}</span>
            </TabsTrigger>
          </TabsList>

          <TabsContent className="min-h-0 flex-1 overflow-y-auto pr-0.5" value="process">
            <div className="rounded-lg border border-border bg-background p-3">
              <ThinkingTimeline events={turn.events} />
            </div>
          </TabsContent>

          <TabsContent className="min-h-0 flex-1 space-y-3 overflow-y-auto pr-0.5" value="evidence">
            {evidenceTotal === 0 ? (
              <div className="rounded-lg border border-dashed border-border bg-background px-4 py-8 text-center text-xs text-muted-foreground">
                当前轮次暂未登记检索依据或核验声明
              </div>
            ) : null}

            {derived.ragTraces.length > 0 ? (
              <div className="space-y-2 rounded-lg border border-border bg-background p-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-foreground">知识库检索依据</span>
                  <Badge variant="outline">{derived.ragSourceCount}</Badge>
                </div>
                <RagSourceTracesView traces={derived.ragTraces} />
              </div>
            ) : null}

            {derived.claims.length > 0 ? (
              <div className="space-y-2 rounded-lg border border-border bg-background p-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-foreground">事实核验与冲突</span>
                  <Badge variant="outline">{derived.claims.length}</Badge>
                </div>
                <ClaimsListView claims={derived.claims} />
              </div>
            ) : null}

            {derived.sources.length > 0 ? (
              <div className="space-y-2 rounded-lg border border-border bg-background p-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-foreground">全部引用来源</span>
                  <Badge variant="outline">{derived.sources.length}</Badge>
                </div>
                <AllSourcesView sources={derived.sources} />
              </div>
            ) : null}
          </TabsContent>

          <TabsContent className="min-h-0 flex-1 overflow-y-auto pr-0.5" value="files">
            <div className="rounded-lg border border-border bg-background p-3">
              <ArtifactShelf files={turn.files} />
            </div>
          </TabsContent>
        </Tabs>
      </div>
    </aside>
  );
}
