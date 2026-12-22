import { useEffect, useMemo, useRef, useState } from "react";
import type { ImperativePanelHandle } from "react-resizable-panels";
import { toast } from "sonner";
import { ChatComposer } from "./components/ChatComposer";
import { ConversationThread } from "./components/ConversationThread";
import { KnowledgeBaseManager } from "./components/KnowledgeBaseManager";
import { deriveTurnData } from "./components/ResearchArtifacts";
import { ResearchInspector } from "./components/ResearchInspector";
import { Sidebar } from "./components/Sidebar";
import { Topbar } from "./components/Topbar";
import { Alert } from "./components/ui/alert";
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from "./components/ui/resizable";
import { Sheet } from "./components/ui/sheet";
import { useDeepAgentSession } from "./hooks/useDeepAgentSession";
import { useTheme } from "./hooks/useTheme";
import { restoreChatTurns } from "./lib/history";
import type { ChatTurn, UploadedItem } from "./types";

const PROMPT_HISTORY_STORAGE_KEY = "deepsearch.promptHistory.v1";
const MAX_PROMPT_HISTORY = 30;

function readSavedPromptHistory(): string[] {
  if (typeof window === "undefined") {
    return [];
  }
  try {
    const raw = window.localStorage.getItem(PROMPT_HISTORY_STORAGE_KEY);
    if (!raw) {
      return [];
    }
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) {
      return [];
    }
    return parsed
      .filter((item): item is string => typeof item === "string" && item.trim().length > 0)
      .slice(-MAX_PROMPT_HISTORY);
  } catch {
    return [];
  }
}

function appendPromptHistory(list: string[], prompt: string): string[] {
  const clean = prompt.trim();
  if (!clean) {
    return list;
  }
  if (list[list.length - 1] === clean) {
    return list;
  }
  return [...list, clean].slice(-MAX_PROMPT_HISTORY);
}

function createTurn(content: string): ChatTurn {
  return {
    id: crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}`,
    content,
    events: [],
    files: [],
    isRunning: true,
    result: "",
    timestamp: new Date().toISOString()
  };
}

function useIsDesktop(): boolean {
  const [isDesktop, setIsDesktop] = useState(() =>
    typeof window !== "undefined" ? window.matchMedia("(min-width: 1024px)").matches : true
  );

  useEffect(() => {
    const media = window.matchMedia("(min-width: 1024px)");
    const listener = (event: MediaQueryListEvent) => setIsDesktop(event.matches);
    media.addEventListener("change", listener);
    return () => media.removeEventListener("change", listener);
  }, []);

  return isDesktop;
}

export default function App() {
  const [query, setQuery] = useState("");
  const [selectedAssistants, setSelectedAssistants] = useState<string[]>([]);
  const [selectedCapabilities, setSelectedCapabilities] = useState<string[]>([]);
  const [savedPromptHistory, setSavedPromptHistory] = useState<string[]>(readSavedPromptHistory);
  const [stagedItems, setStagedItems] = useState<UploadedItem[]>([]);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [knowledgeBaseOpen, setKnowledgeBaseOpen] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [inspectedTurnId, setInspectedTurnId] = useState<string | null>(null);

  const activeTurnIdRef = useRef<string | null>(null);
  const sidebarPanelRef = useRef<ImperativePanelHandle | null>(null);
  const streamRef = useRef<HTMLElement | null>(null);

  const isDesktop = useIsDesktop();
  const { theme, toggleTheme } = useTheme();
  const session = useDeepAgentSession();

  useEffect(() => {
    const activeTurnId = activeTurnIdRef.current;
    if (!activeTurnId) {
      if (session.historyMessages.length === 0) {
        return;
      }
      setTurns((previous) =>
        previous.map((turn, index) =>
          index === previous.length - 1
            ? {
                ...turn,
                files: session.files,
                isRunning: session.isRunning,
                result: session.result || session.lastError || turn.result,
                events: session.events.length ? session.events : turn.events
              }
            : turn
        )
      );
      return;
    }
    setTurns((previous) =>
      previous.map((turn) =>
        turn.id === activeTurnId
          ? {
              ...turn,
              events: session.events,
              files: session.files,
              isRunning: session.isRunning,
              result: session.result || (!session.isRunning ? session.lastError : "")
            }
          : turn
      )
    );
  }, [
    session.events,
    session.files,
    session.historyMessages,
    session.isRunning,
    session.result,
    session.lastError
  ]);

  useEffect(() => {
    activeTurnIdRef.current = null;
    setInspectedTurnId(null);
    setTurns(restoreChatTurns(session.historyMessages));
  }, [session.historyMessages]);

  const currentSessionTitle =
    session.sessionList.find((item) => item.thread_id === session.threadId)?.title ||
    (turns.length > 0 ? turns[0].content : "");

  const inspectedTurn =
    (inspectedTurnId ? turns.find((item) => item.id === inspectedTurnId) : null) ??
    (turns.length > 0 ? turns[turns.length - 1] : null);

  const inspectorCount = inspectedTurn
    ? (() => {
        const d = deriveTurnData(inspectedTurn);
        return d.ragSourceCount + d.claims.length + d.sources.length + inspectedTurn.files.length;
      })()
    : 0;

  const promptHistory = useMemo(() => {
    const merged: string[] = [];
    for (const item of [...savedPromptHistory, ...turns.map((turn) => turn.content)]) {
      const clean = item.trim();
      if (!clean || merged[merged.length - 1] === clean) {
        continue;
      }
      merged.push(clean);
    }
    return merged.slice(-MAX_PROMPT_HISTORY);
  }, [savedPromptHistory, turns]);

  const handle = {
    toggleAssistant(assistantName: string) {
      setSelectedAssistants((previous) =>
        previous.includes(assistantName)
          ? previous.filter((item) => item !== assistantName)
          : [...previous, assistantName]
      );
    },

    toggleCapability(capabilityId: string) {
      setSelectedCapabilities((previous) =>
        previous.includes(capabilityId)
          ? previous.filter((item) => item !== capabilityId)
          : [...previous, capabilityId]
      );
    },

    async submit() {
      const cleanQuery = query.trim();
      if (!cleanQuery) {
        toast.warning("请输入研搜任务");
        return;
      }

      const nextTurn = createTurn(cleanQuery);
      activeTurnIdRef.current = nextTurn.id;
      setInspectedTurnId(nextTurn.id);
      setTurns((previous) => [...previous, nextTurn]);
      setQuery("");
      setSavedPromptHistory((previous) => {
        const next = appendPromptHistory(previous, cleanQuery);
        try {
          window.localStorage.setItem(PROMPT_HISTORY_STORAGE_KEY, JSON.stringify(next));
        } catch {
          // 忽略浏览器存储配额或隐私模式异常
        }
        return next;
      });

      try {
        await session.submitTask(cleanQuery, selectedAssistants, selectedCapabilities);
        session.loadSessionList();
        toast.success("任务已启动，执行过程会实时显示在对话中");
      } catch (error) {
        const msg = error instanceof Error ? error.message : "任务启动失败";
        setTurns((previous) =>
          previous.map((turn) =>
            turn.id === nextTurn.id
              ? {
                  ...turn,
                  isRunning: false,
                  result: msg
                }
              : turn
          )
        );
        toast.error(msg);
      }
    },

    async cancel() {
      try {
        const response = await session.cancelCurrentTask();
        toast.info(
          response.status === "cancelling"
            ? "取消请求已发送，正在等待当前调用结束"
            : "任务已取消"
        );
      } catch (error) {
        toast.error(error instanceof Error ? error.message : "取消任务失败");
      }
    },

    async upload(items: UploadedItem[]) {
      try {
        const response = await session.uploadFiles(items);
        setStagedItems([]);
        toast.success(`已上传 ${response.files.length} 个文件`);
      } catch (error) {
        toast.error(error instanceof Error ? error.message : "上传失败");
      }
    },

    newSession() {
      activeTurnIdRef.current = null;
      setInspectedTurnId(null);
      session.resetSession();
      setTurns([]);
      setQuery("");
      setStagedItems([]);
      setMobileSidebarOpen(false);
    },

    async selectSession(threadId: string) {
      activeTurnIdRef.current = null;
      setMobileSidebarOpen(false);
      try {
        await session.loadSessionHistory(threadId);
      } catch (error) {
        toast.error(error instanceof Error ? error.message : "历史会话加载失败");
      }
    },

    deleteSession(threadId: string) {
      void session.deleteSession(threadId);
    },

    toggleSidebar() {
      if (!isDesktop) {
        setMobileSidebarOpen((prev) => !prev);
        return;
      }
      const panel = sidebarPanelRef.current;
      if (!panel) {
        setSidebarOpen((prev) => !prev);
        return;
      }
      if (panel.isCollapsed()) {
        panel.expand();
        setSidebarOpen(true);
      } else {
        panel.collapse();
        setSidebarOpen(false);
      }
    },

    toggleInspector() {
      setInspectorOpen((prev) => !prev);
    },

    inspectTurn(turnId: string) {
      if (inspectorOpen && inspectedTurn?.id === turnId) {
        setInspectorOpen(false);
        return;
      }
      setInspectedTurnId(turnId);
      setInspectorOpen(true);
    },

    openKnowledgeBase() {
      setMobileSidebarOpen(false);
      setKnowledgeBaseOpen(true);
    },

    closeKnowledgeBase() {
      setKnowledgeBaseOpen(false);
    }
  };

  const sidebarContent = (
    <Sidebar
      connectionState={session.connectionState}
      onDeleteSession={handle.deleteSession}
      onNewSession={handle.newSession}
      onOpenKnowledgeBase={handle.openKnowledgeBase}
      onSelectSession={(id) => {
        void handle.selectSession(id);
      }}
      sessionList={session.sessionList}
      stats={session.stats}
      threadId={session.threadId}
    />
  );

  const mainCanvas = (
    <main className="flex h-full min-w-0 flex-col bg-background">
      <Topbar
        connectionState={session.connectionState}
        inspectorCount={inspectorCount}
        inspectorOpen={inspectorOpen}
        isRunning={session.isRunning}
        onToggleInspector={handle.toggleInspector}
        onToggleSidebar={handle.toggleSidebar}
        onToggleTheme={toggleTheme}
        sidebarOpen={isDesktop ? sidebarOpen : mobileSidebarOpen}
        theme={theme}
        title={currentSessionTitle}
      />

      {session.lastError ? (
        <div className="shrink-0 px-4 pt-3 sm:px-6">
          <div className="mx-auto max-w-3xl">
            <Alert title={session.lastError} variant="destructive" />
          </div>
        </div>
      ) : null}

      <section className="min-h-0 flex-1 overflow-y-auto" ref={streamRef}>
        <ConversationThread
          activeInspectedTurnId={inspectorOpen ? (inspectedTurn?.id ?? null) : null}
          onInspectTurn={handle.inspectTurn}
          turns={turns}
        />
      </section>

      <ChatComposer
        isCancelling={session.isCancelling}
        isRunning={session.isRunning}
        isUploading={session.isUploading}
        onCancel={() => {
          void handle.cancel();
        }}
        onNewSession={handle.newSession}
        onQueryChange={setQuery}
        onStagedItemsChange={setStagedItems}
        onSubmit={() => {
          void handle.submit();
        }}
        onToggleAssistant={handle.toggleAssistant}
        onToggleCapability={handle.toggleCapability}
        onUpload={handle.upload}
        promptHistory={promptHistory}
        query={query}
        selectedAssistants={selectedAssistants}
        selectedCapabilities={selectedCapabilities}
        stagedItems={stagedItems}
        uploadedItems={session.uploadedItems}
      />
    </main>
  );

  return (
    <div className="h-dvh w-full overflow-hidden bg-background text-foreground">
      {isDesktop ? (
        <ResizablePanelGroup autoSaveId="deepsearch-nova-layout-v1" direction="horizontal">
          <ResizablePanel
            collapsible
            collapsedSize={0}
            defaultSize={20}
            maxSize={32}
            minSize={15}
            onCollapse={() => setSidebarOpen(false)}
            onExpand={() => setSidebarOpen(true)}
            order={1}
            ref={sidebarPanelRef}
          >
            {sidebarContent}
          </ResizablePanel>
          <ResizableHandle />

          <ResizablePanel defaultSize={inspectorOpen ? 54 : 80} minSize={38} order={2}>
            {mainCanvas}
          </ResizablePanel>

          {inspectorOpen ? (
            <>
              <ResizableHandle />
              <ResizablePanel defaultSize={26} maxSize={42} minSize={20} order={3}>
                <ResearchInspector
                  onClose={() => setInspectorOpen(false)}
                  turn={inspectedTurn}
                />
              </ResizablePanel>
            </>
          ) : null}
        </ResizablePanelGroup>
      ) : (
        <>
          {mainCanvas}
          <Sheet
            className="max-w-[300px] p-0"
            onOpenChange={setMobileSidebarOpen}
            open={mobileSidebarOpen}
            side="left"
            title="导航与会话"
          >
            <div className="-mx-5 -my-4 h-[calc(100dvh-65px)]">{sidebarContent}</div>
          </Sheet>
          <Sheet
            className="max-w-[420px]"
            onOpenChange={setInspectorOpen}
            open={inspectorOpen}
            side="right"
            title="研搜检查器"
          >
            <div className="-mx-5 -my-4 h-[calc(100dvh-65px)]">
              <ResearchInspector
                onClose={() => setInspectorOpen(false)}
                turn={inspectedTurn}
              />
            </div>
          </Sheet>
        </>
      )}

      <KnowledgeBaseManager onClose={handle.closeKnowledgeBase} open={knowledgeBaseOpen} />
    </div>
  );
}
