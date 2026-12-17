# 多 Worker 部署与执行可靠性

对应 [A01—A13 改造清单](agent-reliability-task-list.md)。本地模式继续使用原启动方式；切到 Redis 模式必须同时配置共享状态、鉴权、存储目录和模型额度。部署配置已加入仓库，不会自动迁移或覆盖原来的 SQLite、MySQL、知识库和上传附件。

## 1. 执行链路

前端提交 → API 创建持久 task_id → Redis Streams 有界队列 → Worker 认领 → 主图并行 task 子助手 → 结构化结果、checkpoint、事件写入 PostgreSQL → WebSocket 转发/HTTP 补发。

- API 的 queued 表示已入 Redis 队列；local 模式使用原进程内任务管理。不要用多个 local API 进程代替 Worker。
- 一个任务内部最多并行 3 个子助手，由模型决定哪些调用独立；有依赖的调用仍顺序进行。
- 子助手默认 90 秒，总图执行默认 240 秒；网络和模型请求仍有自己的超时。成功分支可交付 partial，并保留 SQL CSV；必要来源缺失返回 failed。任务 succeeded 只表示完成交付，答案仍可能是 partial/refused。
- 同步工具在线程中运行，取消协程不会强行杀死线程。网络/SQL 自身超时和写入前的 Worker 归属校验负责限制后续操作；不承诺外部副作用严格执行一次。

## 2. 保留本地启动

根目录 `.env` 使用 `TASK_BACKEND=local`。SQLite checkpoint 默认 `app/data/checkpoints.db`，执行预算、来源登记和 SQL 结果引用保存在 `app/data/runs/`，这些均已忽略 Git。

```powershell
.venv\Scripts\python.exe -m uvicorn app.api.server:app --host 127.0.0.1 --port 8000
```

## 3. Redis + PostgreSQL + 独立 Worker

先备份 `app/sessions.db`、`app/data/`、`app/output/`、`app/updated/` 和 `rag_data/`。把 `docker/.env.example` 复制为根目录 `multiworker.env`（自行加入本地 Git 忽略），填写新的随机 PostgreSQL/Redis 密码和逐用户 `AUTH_USERS`；每个用户绑定 `user_id/tenant_id`，不能共用一个身份密钥模拟隔离。模型/MySQL 参数继续从根 `.env` 读取。

```powershell
docker compose --env-file multiworker.env -f docker/compose.agent.yaml config --quiet
docker compose --env-file multiworker.env -f docker/compose.agent.yaml up -d --build --scale worker=2
docker compose --env-file multiworker.env -f docker/compose.agent.yaml ps
```

API 默认监听 `127.0.0.1:8001`，以免占用本地 8000。前端把 `VITE_API_BASE_URL` 改为此地址、`VITE_WS_BASE_URL` 改为 `ws://localhost:8001`，并保留允许的前端 CORS 域名；远程部署应通过 HTTPS 反向代理访问。不要用 `config` 输出完整配置到公共日志，其中含环境凭据。

容器内业务库使用 `host.docker.internal:3307`；这是宿主 MySQL 的映射地址，不是新增的 PostgreSQL。根据实际 MySQL 配置修改端口，不需要重建现有 MySQL。

API/Worker 必须共用 `app/output`、`app/updated`、`rag_data` 和 `app/data/runs`。当前 Compose 为同一宿主机共享卷；跨主机还需共享文件系统/对象存储适配，不能仅共享 Redis 就宣称跨主机可用。本地 Qdrant 嵌入模式禁止多 Worker 共用，须配置远程 Qdrant；numpy 索引通过 PostgreSQL 锁保护 API 入库/装载，并检测索引文件变化刷新缓存。运行期间不要绕过 API 同时用 CLI 写索引。

新 PostgreSQL 初始没有旧 SQLite 历史。当前未提供自动迁移：保留旧库和本地启动方式，待迁移验证完成再切正式流量；旧 Windows 文件绝对路径迁到 Linux 时也需要映射。切回 local 不会清空旧库。业务 SQL 仍使用同一配置的 MySQL，租户隔离覆盖会话、附件、记忆和知识库；业务库行级权限仍需按业务表/账号另行配置。

Windows 直接启动 Redis 模式时，异步 PostgreSQL 需要 Selector 事件循环：

```powershell
.venv\Scripts\python.exe -m uvicorn app.api.server:app --loop app.core.event_loop:event_loop_factory --port 8001
.venv\Scripts\python.exe -m app.api.worker
```

每个 Worker 单独启动一个终端进程；Linux/Docker 不需要此额外 loop 参数。

## 4. 额度、重试、恢复

| 配置 | 默认 | 含义 |
| --- | --- | --- |
| `LLM_MAX_CONCURRENT` | 8 | 同一供应商全局在途请求上限 |
| `LLM_MAX_CONCURRENT_PER_USER/PER_TENANT` | 2 / 4 | 用户、租户同时在途上限；Redis 模式跨 Worker 共享 |
| `LLM_REQUESTS_PER_MINUTE/TOKENS_PER_MINUTE` | 60 / 200000 | 滚动分钟预留；每次重试重新计入 |
| `LLM_QUEUE_TIMEOUT_SECONDS` | 15 | 模型额度等待期限 |
| `LLM_REQUEST_TIMEOUT_SECONDS/CONNECT_TIMEOUT_SECONDS` | 45 / 10 | 模型请求/连接期限 |
| `AGENT_MAX_MODEL_CALLS/TOOL_CALLS/TOKENS` | 40 / 80 / 400000 | 主/子任务共享预算；恢复继续累计 |
| `AGENT_MAX_EVIDENCE_RECHECKS` | 1 | 每任务最多一次原来源冲突复核；可设 0 关闭，仍扣工具/模型预算 |
| `LLM_RETRY_ATTEMPTS` | 1 | 首次之外最多重试一次，SDK 重试关闭 |
| `TASK_QUEUE_CAPACITY/TTL_SECONDS` | 200 / 600 | 含正在执行消息的队列容量；排队过期失败 |
| `WORKER_CONCURRENCY/LEASE_SECONDS` | 4 / 30 | 单 Worker 任务并发和失联租约 |
| `TASK_MAX_DELIVERIES` | 2 | 最多两次投递，超出进入死信 |

Token 按 UTF-8 请求字节和最大输出保守预留，是保护预算，不是精确 tokenizer 或供应商账单。费用默认关闭；开启 `AGENT_MAX_COST_USD` 必须填输入/输出单价。主 Agent、SQL、RAG 生成/改写/重排、OpenAI 远程 embedding 共用治理入口；离线 Ragas 评测使用单独 judge，不属于线上容量测试。

408/409/429/5xx 和连接瞬时错误有限退避；400/401/403 不重试、不作为服务故障计入熔断。模型和 Tavily 连续失败会熔断，冷却后只允许有限探测。`LLM_FALLBACK_MODEL` 只能在同一个已配置的地址内切模型，默认关闭。RAG 保留本地改写/原排序/检索依据等既有降级；BGE 索引不能用 hash 空间检索。

Worker 心跳续租，失联消息可被其他 Worker 接管；旧 Worker 的任务状态/事件和执行记录写入会被归属校验拒绝。队列是至少一次投递，checkpoint 与外部操作之间仍可能存在重放窗口，不能据此承诺 SQL/文件/外部服务永不重复。

任务创建后的 queued 行同时作为待入队记录；Worker 每 5 秒幂等补入队。Redis 确认丢失时 API 返回 202 和原 task_id，保留追踪入口；确定的队列容量超限返回 429。补入队保留原排队时间和恢复标记。恢复不会重置已消耗的调用/Token/费用预算或原始总期限；超过原期限应重新提交问题。Worker 崩溃留下的模型在途配额会在请求期限后自动到期。

恢复 API：登录后 `POST /api/tasks/{task_id}/resume`，只允许同一用户/租户的最新失败或中断任务，且图仍有未完成节点。使用原 task_id 和 checkpoint，不重新提交用户输入；没有快照或图已结束返回 409。网页目前没有独立恢复按钮，可用 API；succeeded 且答案 partial 的任务应发起新的补查问题。

## 5. 来源、时间与冲突

结果 v3 在真实工具来源登记上关联 `claims`；旧 v2 历史仍可读取。前端显示警告、核验等级、反证及 SQL/原文摘录。

- 库存领域以实际业务数据库为主来源；数据库查询时间不伪装为数据更新时间。
- 内部批准版本通过 `SOURCE_AUTHORITIES` 精确配置，`documents` 填任务真实 `sources` 中的 `approval_key`，格式为 `租户/文档@版本#审核指纹`。指纹绑定正文哈希、生效区间和业务日期；另一租户、同名新版本、复用版本号篡改正文或生效日期均不会继承旧批准。未填审批目录时保持待核实。
- 外部政策配置发布机构的 `web_domains`。正文自称权威、仿冒后缀域名和转载数量不提高等级；未配置来源保持待核实。
- 高/中/低/待核实是规则等级，不能解释为答案正确百分比。连续原文必须包含实体、属性、值及已声明的单位/范围；这能发现明显编造与错口径，不能替代完整语义蕴含判断或人工核实。
- 先检查有效区间，再以 `2 ** (-age / half_life)` 排序。新闻默认 30 天、库存 1 天，稳定制度默认不衰减；时间未知不冒充新鲜，超过一个半衰期的动态资料不作为高等级裁决依据。参数还需业务样本校准。
- RAG 工具支持 `as_of`，日期按 UTC 解释，明确时区的时间转换为 UTC；有效期结束时点不含该时点。历史查询只使用保留的证据，已覆盖旧版本不能恢复成历史档案。
- 同实体、属性、单位、范围和业务时点才比较互斥值。数值及明确的 kg/g/mg、万元/元换算后比较，ISO 日期及时区统一；实体别名和箱/盒包装关系不猜测，缺换算关系则待核实。唯一有效主来源可被选择，反证保留；无法确定则 partial/待核实，不平均矛盾数字、不按转载多数投票。
- 未解决冲突最多复核一次已登记来源：重跑原来的只读 SQL、按原逻辑文档过滤 RAG、提取管理员配置的官方网页原地址。不会把内部事实拼成公开搜索问题。复核最多使用剩余期限中的 30 秒，计入累计预算；崩溃恢复不重置次数。旧证据保留，复核后仍无法确定或依赖故障时提示人工核实。

## 6. 验证和观测

```powershell
.venv\Scripts\python.exe -m pytest -q
cd frontend
pnpm test
pnpm build
```

独立基础设施测试见 `docker/compose.test-infra.yaml`，通过专用 `TEST_POSTGRES_URL`、`TEST_REDIS_URL` 和 `RELIABILITY_INFRA_TEST=1` 运行 `tests/test_live_infrastructure.py`、`tests/test_multiworker_live.py`；必须指向隔离测试库。模型响应在本机模拟，不发送业务数据。

事件包括 `subtask_status`、`execution_usage`、`evidence_recheck`；有队列/分支耗时、模型尝试数、Token/费用预留、熔断和事实裁决计数。Redis 模式下 Worker 每 5 秒发布指标快照，15 秒过期；`/api/metrics` 同时输出 API 本地指标和带 `worker_id` 哈希标签的各 Worker 指标。例如 `sum(tasks_completed_total{worker_id!=""})` 可汇总活跃 Worker 已完成数，`workers_live` 为当前有快照的实例数，`worker_metrics_available=0` 表示本轮 Redis 汇集失败。

Worker 指标含 `process_rss_bytes`、`process_python_threads`、Windows `process_handles` 或 Linux `process_open_fds`，以及 `worker_tasks_active`。实例重启会重置该实例计数；快照 TTL 不是指标历史库，失联实例会消失。需外部 Prometheus 定期采集、保留时间序列并处理 counter 重置，不能用当前快照当作全生命周期账本；现有耗时汇总没有全局 P95，P95 取自独立压测的逐任务数据。

完整任务模拟压测可单独复现（沿用专用测试容器环境变量）：

```powershell
$env:RELIABILITY_INFRA_TEST="1"
$env:RELIABILITY_TASK_LOAD_REPORT="tmpdir/reliability-task-load-report.json"
.venv\Scripts\python.exe -m pytest tests/test_multiworker_live.py -k burst -q --tb=short
```

它经真实 API 任务提交函数的 ASGI HTTP 入口并发提交 200 个任务，采用独立 PostgreSQL schema、真实 Redis、两个 Worker 和本机假模型；队列容量设为 64，模型全局并发为 3。报告区分接收、预期 429 拒绝与已接收任务失败，记录任务 P95、吞吐、8 用户完成情况、短期资源曲线和 Worker 退出后的连接回收。HTTP 使用内存传输，不能代表公网、反向代理或多 API 进程容量；短期采样不证明长期无泄漏。真实供应商容量、小时级长稳和费用账单仍需部署后验证，不能宣传支持 200 个实际模型并发。

来源规则可单独评测：

```powershell
.venv\Scripts\python.exe -m app.agent.eval_evidence --dataset examples/evidence-policy-cases.json --output tmpdir/evidence-policy-report.json
```

报告分别统计正确采信、错误采信、错误拒答、遗漏冲突、误报冲突和采信覆盖率，逐条记录实际/预期裁决及置信等级理由。示例含 19 个合成场景、29 条事实，覆盖同名药品、错时点、时区、质量换算、包装换算未知、批次/汇总、重复转载、未来/过期/未批准制度和伪造引用。它不是 Ragas，也不是人工核实事实的正确率或概率校准。用户已确认先完成合成评测，真实业务准确率保留待验收；上线前仍应补充业务独立标注留出集。
