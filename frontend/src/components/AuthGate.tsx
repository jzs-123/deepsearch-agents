import {
  ArrowRight,
  Compass,
  Database,
  Eye,
  EyeOff,
  FileSearch,
  Globe,
  HelpCircle,
  KeyRound,
  Loader2,
  RefreshCw,
  ShieldCheck
} from "lucide-react";
import { motion } from "motion/react";
import { useEffect, useState, type ChangeEvent, type FormEvent, type ReactNode } from "react";
import { fetchAuthStatus, loginWithApiKey } from "../lib/api";
import { Alert } from "./ui/alert";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import { Input } from "./ui/input";

export interface AuthGateProps {
  children: ReactNode;
}

const CAPABILITIES = [
  {
    index: "01",
    label: "公开网页",
    detail: "实时检索、来源去重与时间有效性校验",
    icon: Globe
  },
  {
    index: "02",
    label: "业务数据",
    detail: "只读 AST 护栏校验与结构化原表交付",
    icon: Database
  },
  {
    index: "03",
    label: "内部知识",
    detail: "混合检索、阈值标定与段落级原文溯源",
    icon: FileSearch
  }
];

export function AuthGate({ children }: AuthGateProps) {
  const [status, setStatus] = useState<"loading" | "login" | "ready" | "unavailable">("loading");
  const [attempt, setAttempt] = useState(0);
  const [apiKey, setApiKey] = useState("");
  const [showKey, setShowKey] = useState(false);
  const [fieldError, setFieldError] = useState("");
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);

  useEffect(() => {
    let disposed = false;
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 10000);
    fetchAuthStatus(controller.signal)
      .then((result) => {
        if (!disposed) {
          setStatus(result.authenticated ? "ready" : "login");
        }
      })
      .catch(() => {
        if (!disposed) {
          setStatus("unavailable");
        }
      })
      .finally(() => window.clearTimeout(timeout));
    return () => {
      disposed = true;
      window.clearTimeout(timeout);
      controller.abort();
    };
  }, [attempt]);

  const handle = {
    retry() {
      setError("");
      setFieldError("");
      setStatus("loading");
      setAttempt((value) => value + 1);
    },
    apiKeyChange(event: ChangeEvent<HTMLInputElement>) {
      setApiKey(event.target.value);
      if (fieldError) {
        setFieldError("");
      }
    },
    toggleShowKey() {
      setShowKey((prev) => !prev);
    },
    async submit(event: FormEvent<HTMLFormElement>) {
      event.preventDefault();
      if (!apiKey.trim()) {
        setFieldError("请输入管理员分配的访问密钥");
        return;
      }
      setPending(true);
      setError("");
      setFieldError("");
      try {
        await loginWithApiKey(apiKey);
        setStatus("ready");
      } catch (reason) {
        if (reason instanceof TypeError) {
          setStatus("unavailable");
        } else {
          setError(reason instanceof Error ? reason.message : "登录失败，请重新输入访问密钥。");
        }
      } finally {
        setPending(false);
      }
    }
  };

  if (status === "ready") {
    return <>{children}</>;
  }

  const statusBadge =
    status === "loading" ? (
      <Badge variant="outline">
        <span className="size-1.5 rounded-full bg-accent animate-pulse" />
        正在连接服务
      </Badge>
    ) : status === "unavailable" ? (
      <Badge variant="destructive">
        <span className="size-1.5 rounded-full bg-destructive" />
        服务暂时无法连接
      </Badge>
    ) : (
      <Badge variant="success">
        <span className="size-1.5 rounded-full bg-success" />
        工作台已启用访问验证
      </Badge>
    );

  const headingText =
    status === "unavailable"
      ? "连接暂时中断"
      : status === "loading"
        ? "正在打开工作台"
        : "欢迎进入深度研搜";

  const capabilityItems: ReactNode[] = [];
  for (const item of CAPABILITIES) {
    const Icon = item.icon;
    capabilityItems.push(
      <div
        className="flex items-start gap-3 rounded-lg border border-white/10 bg-white/[0.03] px-3.5 py-3"
        key={item.index}
      >
        <div className="mt-0.5 flex size-7 shrink-0 items-center justify-center rounded-md border border-white/10 bg-white/[0.06] text-zinc-200">
          <Icon className="size-3.5" strokeWidth={1.75} aria-hidden />
        </div>
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span className="font-mono text-[11px] text-zinc-400 tabular-nums">{item.index}</span>
            <span className="text-sm font-medium text-zinc-100">{item.label}</span>
          </div>
          <p className="mt-0.5 text-xs leading-relaxed text-zinc-400">{item.detail}</p>
        </div>
      </div>
    );
  }

  return (
    <main className="grid min-h-dvh w-full bg-background lg:grid-cols-[minmax(420px,1.05fr)_minmax(420px,1fr)]">
      {/* 左侧深炭黑极简品牌叙事区 */}
      <section
        aria-label="DeepSearch 深度研搜"
        className="relative hidden flex-col justify-between overflow-hidden bg-zinc-950 p-10 text-zinc-100 lg:flex"
      >
        <div
          aria-hidden
          className="pointer-events-none absolute inset-0 opacity-30"
          style={{
            backgroundImage:
              "radial-gradient(circle at 1px 1px, rgba(255,255,255,0.16) 1px, transparent 0)",
            backgroundSize: "24px 24px"
          }}
        />
        <div className="relative z-10 flex items-center gap-3">
          <div className="flex size-8 items-center justify-center rounded-md border border-white/15 bg-white text-zinc-950">
            <Compass className="size-4" strokeWidth={2} aria-hidden />
          </div>
          <div>
            <div className="font-mono text-xs font-semibold tracking-widest text-zinc-100">
              DEEPSEARCH
            </div>
            <div className="text-xs text-zinc-400">多智能体研究工作台</div>
          </div>
        </div>

        <motion.div
          animate={{ opacity: 1, y: 0 }}
          className="relative z-10 my-auto max-w-md space-y-8 py-10"
          initial={{ opacity: 0, y: 10 }}
          transition={{ duration: 0.35, ease: [0.22, 1, 0.36, 1] }}
        >
          <div className="space-y-4">
            <p className="font-mono text-[11px] tracking-[0.18em] text-zinc-400 uppercase">
              FROM QUESTION TO EVIDENCE
            </p>
            <h1 className="text-4xl font-semibold tracking-tight leading-[1.15] text-white">
              让每一次追问，
              <br />
              都有<span className="text-blue-400">据</span>可循。
            </h1>
            <p className="text-sm leading-relaxed text-zinc-400">
              连接信息，协同推理。把复杂研究问题拆解为可验证、可追溯、可交付的结构化答案。
            </p>
          </div>

          <div className="space-y-2.5">{capabilityItems}</div>
        </motion.div>

        <div className="relative z-10 flex items-center justify-between border-t border-white/10 pt-5 font-mono text-[11px] text-zinc-500">
          <span>检索 · 推理 · 核验 · 交付</span>
          <span>DEEPSEARCH OS</span>
        </div>
      </section>

      {/* 右侧纯净认证面板 */}
      <section
        aria-labelledby="auth-title"
        className="flex flex-col justify-between bg-background px-6 py-8 sm:px-12"
      >
        <div className="flex items-center justify-between text-xs text-muted-foreground">
          <div className="flex items-center gap-2 lg:hidden">
            <span className="flex size-6 items-center justify-center rounded bg-primary text-primary-foreground">
              <Compass className="size-3.5" strokeWidth={2} aria-hidden />
            </span>
            <span className="font-medium text-foreground">深度研搜</span>
          </div>
          <span className="hidden lg:inline">你的研究，从这里开始</span>
          <ShieldCheck className="size-4 text-muted-foreground" strokeWidth={1.75} aria-hidden />
        </div>

        <motion.div
          animate={{ opacity: 1, y: 0 }}
          className="mx-auto my-auto w-full max-w-sm space-y-6 py-10"
          initial={{ opacity: 0, y: 8 }}
          transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
        >
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <span className="font-mono text-[11px] tracking-[0.14em] text-muted-foreground uppercase">
                RESEARCH WORKSPACE
              </span>
              {statusBadge}
            </div>
            <h2 className="text-2xl font-semibold tracking-tight text-foreground" id="auth-title">
              {headingText}
            </h2>
          </div>

          {status === "loading" ? (
            <div
              className="flex items-center gap-3 rounded-lg border border-border bg-surface px-4 py-5 text-sm text-muted-foreground"
              role="status"
            >
              <Loader2 className="size-4 animate-spin text-accent" aria-hidden />
              <span>正在检查工作台状态，请稍候…</span>
            </div>
          ) : null}

          {status === "unavailable" ? (
            <div className="space-y-4">
              <p className="text-sm leading-relaxed text-muted-foreground">
                暂时无法确认工作台状态。请检查后端服务和网络连接，然后重试。
              </p>
              <div className="rounded-lg border border-border bg-surface px-3.5 py-3 text-xs leading-relaxed text-muted-foreground">
                点击重新连接后会再次确认是否需要登录，你现在无需输入访问密钥。
              </div>
              <Button className="w-full" onClick={handle.retry} size="lg">
                <RefreshCw className="size-4" strokeWidth={1.75} aria-hidden />
                重新连接
              </Button>
            </div>
          ) : null}

          {status === "login" ? (
            <div className="space-y-5">
              <p className="text-sm leading-relaxed text-muted-foreground">
                输入你的访问密钥，继续探索问题背后的答案。
              </p>

              {error ? <Alert title={error} variant="destructive" /> : null}

              <form className="space-y-4" noValidate onSubmit={handle.submit}>
                <div className="space-y-1.5">
                  <label className="text-xs font-medium text-foreground" htmlFor="workspace-api-key">
                    访问密钥
                  </label>
                  <div className="relative">
                    <KeyRound
                      className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground"
                      strokeWidth={1.75}
                      aria-hidden
                    />
                    <Input
                      aria-invalid={Boolean(fieldError)}
                      autoComplete="current-password"
                      className="h-10 pr-10 pl-9 font-mono"
                      disabled={pending}
                      id="workspace-api-key"
                      onChange={handle.apiKeyChange}
                      placeholder="输入你的工作台访问密钥"
                      type={showKey ? "text" : "password"}
                      value={apiKey}
                    />
                    <button
                      aria-label={showKey ? "隐藏访问密钥" : "显示访问密钥"}
                      className="absolute top-1/2 right-2.5 inline-flex size-6 -translate-y-1/2 items-center justify-center rounded text-muted-foreground transition-colors hover:text-foreground"
                      onClick={handle.toggleShowKey}
                      tabIndex={-1}
                      type="button"
                    >
                      {showKey ? (
                        <EyeOff className="size-4" strokeWidth={1.75} aria-hidden />
                      ) : (
                        <Eye className="size-4" strokeWidth={1.75} aria-hidden />
                      )}
                    </button>
                  </div>
                  {fieldError ? (
                    <p className="text-xs text-destructive" role="alert">
                      {fieldError}
                    </p>
                  ) : null}
                </div>

                <Button className="w-full" disabled={pending} size="lg" type="submit">
                  {pending ? (
                    <>
                      <Loader2 className="size-4 animate-spin" aria-hidden />
                      正在验证…
                    </>
                  ) : (
                    <>
                      进入工作台
                      <ArrowRight className="size-4" strokeWidth={1.75} aria-hidden />
                    </>
                  )}
                </Button>
              </form>

              <details className="group rounded-lg border border-border bg-surface/70 px-3.5 py-2.5 text-xs text-muted-foreground">
                <summary className="flex cursor-pointer list-none items-center gap-2 font-medium text-foreground select-none">
                  <HelpCircle className="size-3.5 text-muted-foreground" strokeWidth={1.75} aria-hidden />
                  访问密钥在哪里？
                </summary>
                <div className="mt-2.5 space-y-1.5 border-t border-border pt-2.5 leading-relaxed">
                  <p>
                    团队成员请向部署管理员获取。自行部署时，在项目根目录{" "}
                    <code className="rounded bg-muted px-1 py-0.5 font-mono text-[11px] text-foreground">
                      .env
                    </code>{" "}
                    的{" "}
                    <code className="rounded bg-muted px-1 py-0.5 font-mono text-[11px] text-foreground">
                      AUTH_API_KEY
                    </code>{" "}
                    或{" "}
                    <code className="rounded bg-muted px-1 py-0.5 font-mono text-[11px] text-foreground">
                      AUTH_USERS
                    </code>{" "}
                    中配置。
                  </p>
                  <p>
                    这是工作台的登录凭证，请勿填写模型服务的 API Key。关闭认证的本地环境会直接进入工作台。
                  </p>
                </div>
              </details>
            </div>
          ) : null}
        </motion.div>

        <footer className="flex flex-wrap items-center justify-between gap-2 border-t border-border pt-4 text-[11px] text-muted-foreground">
          <span>一个问题，调动整支研究团队。</span>
          <span className="font-mono tracking-wider">POWERED BY DEEPSEARCH AGENTS</span>
        </footer>
      </section>
    </main>
  );
}
