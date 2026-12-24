"""有界的数据库查询：固定口径、校验 SQL、执行一次并保存原始结果。"""

import asyncio
import csv
import json
import re
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field
from sqlglot import exp, parse, parse_one
from sqlglot.optimizer.qualify import qualify

from app.api.context import get_session_context
from app.api.monitor import monitor
from app.tools.db_tools import execute_database_query, get_database_schema
from app.utils.sql_guard import assert_readonly_sql


class QueryOrder(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expression: str
    direction: Literal["asc", "desc"]


class QueryJoin(BaseModel):
    model_config = ConfigDict(extra="forbid")
    condition: str
    kind: Literal["inner", "left", "right"] = "inner"


class QueryContract(BaseModel):
    """从原始问题提取一次，SQL 纠错时不能修改此口径。表达式使用真实表名.列名。"""
    model_config = ConfigDict(extra="forbid")
    tables: list[str] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    joins: list[QueryJoin] = Field(default_factory=list)
    where: str = ""
    group_by: list[str] = Field(default_factory=list)
    having: str = ""
    order_by: list[QueryOrder] = Field(default_factory=list)
    limit: int | None = Field(default=None, gt=0, le=10000)
    distinct: bool = False
    response_mode: Literal["table", "analysis"] = "table"
    clarification: str = Field(
        default="",
        description="仅在问题存在歧义、缺失字段、涉及写操作或必须拒答时填写给用户的澄清/拒答说明；正常可执行的查询及口径修正重试时必须严格留空字符串 ''，严禁填写修改日志或备注。",
    )


class SQLDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sql: str


def _normalize_sql_expr(expr: str) -> str:
    """将模型受中文问句影响误写的全角单引号规范为英文单引号，并校验可被 sqlglot 解析。"""
    text = (expr or "").strip()
    if not text:
        return ""
    fixed = text.replace("‘", "'").replace("’", "'")
    try:
        parse_one(fixed, read="mysql")
        return fixed
    except Exception:
        # 处理单引号奇数次且以 % 结尾的典型 LIKE 漏右引号失误
        if fixed.count("'") % 2 == 1 and fixed.endswith("%"):
            fixed = fixed + "'"
        parse_one(fixed, read="mysql")
        return fixed


def validate_contract(question: str, contract: QueryContract, schema: dict):
    """核对口径表达式语法与药品库存原文约束，避免损坏或误读的口径被固定下来。"""
    if contract.where:
        contract.where = _normalize_sql_expr(contract.where)
    if contract.having:
        contract.having = _normalize_sql_expr(contract.having)
    for join in contract.joins:
        if join.condition:
            join.condition = _normalize_sql_expr(join.condition)
    contract.columns = [_normalize_sql_expr(c) for c in contract.columns if (c or "").strip()]
    contract.group_by = [_normalize_sql_expr(g) for g in contract.group_by if (g or "").strip()]
    for order_item in contract.order_by:
        order_item.expression = _normalize_sql_expr(order_item.expression)
    schema_lower = {k.lower(): k for k in schema}
    dedup_tables: list[str] = []
    for tbl in contract.tables:
        t_clean = (tbl or "").strip().strip("`").lower()
        if not t_clean:
            continue
        if "." in t_clean:
            parts = [p.strip().strip("`") for p in t_clean.split(".") if p.strip()]
            if len(parts) == 2 and parts[0] == parts[1] and parts[0] in schema_lower:
                t_clean = parts[0]
        if t_clean not in schema_lower:
            raise ValueError(f"查询口径包含不存在的表：{tbl}")
        canonical_tbl = schema_lower[t_clean]
        if canonical_tbl not in dedup_tables:
            dedup_tables.append(canonical_tbl)
    contract.tables = dedup_tables
    if not contract.tables or not contract.columns:
        raise ValueError("查询口径必须包含至少一张真实表和至少一个返回字段")
    ambiguous_ranking = re.search(r"(卖得最好|卖的最好|最畅销|最热门|表现最好|业绩最好|最好卖)", question)
    explicit_metric = re.search(
        r"(销售额|金额|收入|营收|销量|销售数量|数量|订单|笔数|次数|库存|单价|客单价|件数)",
        question,
    )
    if ambiguous_ranking and not explicit_metric:
        raise ValueError(
            f"原始问题仅提及模糊口径“{ambiguous_ranking.group(1)}”，未明确排序指标（如总销售额、总销售数量或订单笔数），不得自行猜测，请填写 clarification 请求用户澄清"
        )
    unsupported_window = re.search(
        r"(窗口函数|ROW_NUMBER|DENSE_RANK|\bRANK\s*\(|OVER\s*\(|每[个类种][^，,。；;]{1,10}(?:中|内|里)?(?:排名)?前\s*\d+|各[^，,。；;]{1,8}(?:中|内|里)?(?:排名)?前\s*\d+)",
        question,
        re.IGNORECASE,
    )
    if unsupported_window:
        raise ValueError(
            f"原始问题要求“{unsupported_window.group(1)}”，当前仅支持单层 SELECT/JOIN/GROUP BY，暂不支持窗口函数或分组内 Top-N，不得静默降级返回全量，请在 clarification 中说明限制"
        )
    all_exprs = (
        list(contract.columns)
        + ([contract.where] if contract.where else [])
        + ([contract.having] if contract.having else [])
        + list(contract.group_by)
        + [o.expression for o in contract.order_by]
        + [j.condition for j in contract.joins if j.condition]
    )
    referenced_tables = set()
    for expr_str in all_exprs:
        for col in parse_one(expr_str, read="mysql").find_all(exp.Column):
            if col.table:
                t_ref = col.table.lower()
                if t_ref not in schema_lower:
                    raise ValueError(f"查询口径引用了不存在的表：{col.table}")
                referenced_tables.add(schema_lower[t_ref])
    missing_tables = referenced_tables - set(contract.tables)
    if missing_tables:
        raise ValueError(f"查询口径表达式引用了未声明在 tables 中的表：{sorted(missing_tables)}")
    if len(contract.tables) == 1 and contract.joins:
        raise ValueError("单表查询口径不得包含多余 joins")
    if len(contract.tables) > 1 and len(contract.joins) < len(contract.tables) - 1:
        raise ValueError(
            "多表查询口径必须提供与表数量匹配的 joins 关联条件；未实际使用的表不得放入 tables"
        )
    if contract.group_by:
        group_exprs = {
            parse_one(g, read="mysql").sql(dialect="mysql", normalize=True).lower()
            for g in contract.group_by
        }
        for col_str in contract.columns:
            node = parse_one(col_str, read="mysql")
            if isinstance(node, exp.Alias):
                node = node.this
            if any(isinstance(n, exp.AggFunc) for n in node.walk()):
                continue
            cols = list(node.find_all(exp.Column))
            if not cols:
                continue
            norm_expr = node.sql(dialect="mysql", normalize=True).lower()
            if norm_expr in group_exprs:
                continue
            if all(c.sql(dialect="mysql", normalize=True).lower() in group_exprs for c in cols):
                continue
            raise ValueError(
                f"存在 GROUP BY 时，columns 中的非分组字段（{col_str}）必须使用聚合函数（如 SUM/COUNT/AVG）或加入 group_by，不得写裸列"
            )
    if "quantity_on_hand" not in schema.get("inventory", {}):
        return
    match = re.search(r"库存(?:量)?\s*(大于等于|小于等于|不小于|不大于|至少|至多|大于|小于|超过|等于|>=|<=|>|<|=)\s*(-?\d+(?:\.\d+)?)", question)
    operators = {"大于等于": ">=", "不小于": ">=", "至少": ">=", "小于等于": "<=", "不大于": "<=", "至多": "<=", "大于": ">", "超过": ">", "小于": "<", "等于": "="}
    aggregate = any(word in question for word in ("总库存", "汇总", "合计", "求和"))
    if match and not aggregate:
        expected = parse_one(f"inventory.quantity_on_hand {operators.get(match[1], match[1])} {match[2]}", read="mysql")
        actual = parse_one(contract.where, read="mysql") if contract.where else None
        parts = list(actual.flatten()) if isinstance(actual, exp.And) else [actual]
        if not any(part == expected for part in parts):
            raise ValueError("查询口径未保留原始库存阈值和比较符")
    order = re.search(r"按\s*库存(?:量)?\s*(升序|降序|从小到大|从大到小)", question)
    if order and not aggregate:
        direction = "asc" if order[1] in ("升序", "从小到大") else "desc"
        if not contract.order_by or contract.order_by[0].expression != "inventory.quantity_on_hand" or contract.order_by[0].direction != direction:
            raise ValueError("查询口径未保留原始库存排序")
    requested = re.search(r"(?:列出|返回|展示|显示)(.*)", question)
    if requested:
        fields = {"药品名称": "drugs.generic_name", "批次号": "inventory.batch_number", "仓库位置": "inventory.warehouse_location", "过期日期": "inventory.expiry_date"}
        for label, column in fields.items():
            if label in requested[1] and column not in contract.columns:
                raise ValueError(f"查询口径遗漏要求字段：{label}")
        if "批次号" in requested[1] and not aggregate and contract.group_by:
            raise ValueError("要求批次明细，不得改成药品汇总")


def validate_query(sql: str, contract: QueryContract, schema: dict) -> str:
    """比较语法树，避免条件、字段、排序或统计粒度在 SQL 生成阶段漂移。"""
    try:
        if not contract.tables or not contract.columns:
            raise ValueError("查询口径必须包含真实表和返回字段")
        trees = parse(assert_readonly_sql(sql), read="mysql")
        if len(trees) != 1 or not isinstance(trees[0], exp.Select):
            raise ValueError("只能执行一条 SELECT 查询")
        tree = trees[0]
        # shortcut: 单层 SELECT/JOIN/GROUP BY；复杂子查询须单独扩展口径校验后放行。
        if len(list(tree.find_all(exp.Select))) != 1 or tree.args.get("with_"):
            raise ValueError("暂不支持子查询或 CTE，请拆分需求")
        if tree.args.get("into") or tree.args.get("locks"):
            raise ValueError("禁止导出服务器文件或加锁")
        if any(t.db or t.catalog or t.name not in schema for t in tree.find_all(exp.Table)):
            raise ValueError("表不存在或不属于当前业务库")
        if any(isinstance(n, (exp.Anonymous, exp.Window)) for n in tree.walk()):
            raise ValueError("暂不支持自定义函数或窗口函数")
        tree = qualify(tree, dialect="mysql", schema=schema, quote_identifiers=False, identify=False)
        aliases = {t.alias_or_name.lower(): t.name.lower() for t in tree.find_all(exp.Table)}
        output_aliases = {n.alias: n.this for n in tree.expressions if isinstance(n, exp.Alias)}

        def canonical(node):
            if node is None:
                return ""
            if isinstance(node, str):
                node = parse_one(node, read="mysql")
            node = node.copy()
            if isinstance(node, exp.Alias):
                node = node.this
            node = node.transform(lambda n: output_aliases[n.name].copy() if isinstance(n, exp.Column) and not n.table and n.name in output_aliases else n)
            for column in node.find_all(exp.Column):
                column.set("table", exp.to_identifier(aliases.get(column.table.lower(), column.table.lower())))
            return node.sql(dialect="mysql", normalize=True)

        def conditions(node):
            if node is None or node == "":
                return []
            if isinstance(node, str):
                node = parse_one(node, read="mysql")
            if isinstance(node, (exp.Where, exp.Having)):
                node = node.this
            parts = node.flatten() if isinstance(node, exp.And) else [node]
            return sorted(canonical(part) for part in parts)

        if sorted(t.name.lower() for t in tree.find_all(exp.Table)) != sorted(t.lower() for t in contract.tables):
            raise ValueError("查询表与原始口径不一致")
        projections = {canonical(n) for n in tree.expressions}
        if any(canonical(column) not in projections for column in contract.columns):
            raise ValueError("缺少要求返回的字段或聚合表达式")
        if conditions(tree.args.get("where")) != conditions(contract.where):
            raise ValueError("WHERE 筛选条件与原始口径不一致")
        if conditions(tree.args.get("having")) != conditions(contract.having):
            raise ValueError("HAVING 聚合筛选与原始口径不一致")
        groups = tree.args.get("group")
        if sorted(canonical(n) for n in (groups.expressions if groups else [])) != sorted(canonical(n) for n in contract.group_by):
            raise ValueError("分组粒度与原始口径不一致")
        joins = tree.args.get("joins") or []
        if any(not j.args.get("on") for j in joins) or sorted((canonical(j.args.get("on")), (j.args.get("side") or "inner").lower()) for j in joins) != sorted((canonical(n.condition), n.kind) for n in contract.joins):
            raise ValueError("表关联条件与原始口径不一致")
        order = tree.args.get("order")
        actual_order = order.expressions if order else []
        for index, required in enumerate(contract.order_by):
            if index >= len(actual_order) or canonical(actual_order[index].this) != canonical(required.expression) or bool(actual_order[index].args.get("desc")) != (required.direction == "desc"):
                raise ValueError("排序字段或方向与原始口径不一致")
        limit = tree.args.get("limit")
        if (int(limit.expression.this) if limit else None) != contract.limit or tree.args.get("offset"):
            raise ValueError("不得自行截断或跳过记录")
        if bool(tree.args.get("distinct")) != contract.distinct:
            raise ValueError("去重口径不一致")
        if not contract.group_by and any(isinstance(n, exp.AggFunc) for n in tree.walk()) and not any(isinstance(n, exp.AggFunc) for c in contract.columns for n in parse_one(c, read="mysql").walk()):
            raise ValueError("明细查询不得改成聚合查询")
        return tree.sql(dialect="mysql")
    except Exception as exc:
        raise ValueError(f"SQL 校验失败：{exc}") from exc


@dataclass
class DatabaseRun:
    question: str
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    result: str | None = None
    answer: str = ""
    artifact: str = ""
    row_count: int = 0
    status: str = "failed"
    response_mode: str = "table"
    restore_path: Path | None = None

    def restore(self):
        if self.restore_path and self.restore_path.is_file():
            saved = json.loads(self.restore_path.read_text(encoding="utf-8"))
            if saved.get("question") != self.question:
                raise ValueError("数据库恢复记录与原始需求不一致")
            for key in ("result", "answer", "artifact", "row_count", "status", "response_mode"):
                setattr(self, key, saved[key])

    def persist(self):
        if self.restore_path and self.result:
            from app.api.task_store import worker_write_guard, WorkerOwnershipLost
            try:
                with worker_write_guard():
                    data = {key: getattr(self, key) for key in ("question", "result", "answer", "artifact", "row_count", "status", "response_mode")}
                    temporary = self.restore_path.with_suffix(".tmp")
                    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                    temporary.replace(self.restore_path)
            except WorkerOwnershipLost:
                return


database_run: ContextVar[DatabaseRun | None] = ContextVar("database_run", default=None)


async def _structured(schema, messages):
    from app.agent.llm import model
    from app.core.config import settings
    if urlparse(settings.openai_base_url).hostname == "api.deepseek.com":
        model = model.model_copy(update={"extra_body": {**(model.extra_body or {}), "thinking": {"type": "disabled"}}})
    return await model.with_structured_output(schema, method="function_calling").ainvoke(messages)


def _result_files(scope, sql, columns, rows, truncated):
    session_dir = get_session_context()
    if not session_dir:
        raise ValueError("缺少会话目录，无法保存数据库结果")
    filename = f"database-{uuid.uuid4().hex[:8]}.csv"
    from app.api.task_store import worker_write_guard
    with worker_write_guard():
        with (Path(session_dir) / filename).open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(columns)
            writer.writerows(rows)
    scope.artifact = filename
    scope.row_count = len(rows)
    scope.status = "partial" if truncated else "success"

    def cell(value):
        return ("" if value is None else str(value)).replace("|", "\\|").replace("\r", " ").replace("\n", " ")

    def table(records):
        return "\n".join(["| " + " | ".join(map(cell, columns)) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"] + ["| " + " | ".join(map(cell, row)) + " |" for row in records])

    count = f"查询返回 {len(rows)} 条记录。" if not truncated else f"结果超过 10000 条，仅导出前 {len(rows)} 条，尚未核验总数。请缩小筛选范围。"
    scope.answer = count + "\n\n" + table(rows) + f"\n\n已导出结果：`{filename}`。"
    from app.agent.evidence import register_source
    from datetime import datetime, timezone
    source = register_source("database",filename,"数据库查询原始结果",count+"\n"+table(rows[:10]),
        locator=sql, observed_at=datetime.now(timezone.utc).isoformat())
    return json.dumps({"status": scope.status, "row_count": len(rows), "truncated": truncated,
        "sql": sql, "columns": columns, "artifact": filename,
        "source_id": source.source_id,
        "preview": table(rows[:10]), "preview_rows": min(10, len(rows)),
        "instruction": "查询已完成。预览不是全部数据；完整数据在 CSV 文件中，不要重新查询剩余记录或重数预览。使用核验条数，引用现有文件。"}, ensure_ascii=False)


async def run_database_query(state):
    scope = database_run.get() or DatabaseRun(state["messages"][-1].text)
    async with scope.lock:
        if scope.result is None:
            try:
                schema = await asyncio.to_thread(get_database_schema)
                contract_messages = [
                    SystemMessage(content=
                        "从原始需求提取不可变查询口径，不生成 SQL。表/列必须来自结构信息；表达式必须用真实表名.列名，不用别名。"
                        "WHERE/HAVING 填完整合法 MySQL 条件（字符串值必须使用英文单引号 '，严禁使用中文引号或漏写闭合引号）；joins 填 ON 条件及 inner/left/right 类型。用户未要求汇总时禁止 SUM/GROUP BY；存在 group_by 时，columns 中除分组字段外的指标列必须写成完整聚合表达式（如 SUM(表.列)、COUNT(表.列)），严禁写裸列。"
                        "要求批次号、仓库位置或过期日期表示批次明细。保留比较符、阈值和排序方向，加入排序字段便于核验。"
                        "limit 仅在用户明确指定条数时填写，否则为 null。直接取数 response_mode=table；要求分析或报告时为 analysis。"
                        "当问题存在口径歧义（例如只说‘卖得最好/最畅销/表现最好’而未明确按销售数量、总销售额还是订单笔数等具体排序指标）、缺失业务字段、涉及写操作、要求窗口函数/CTE/子查询/分组内 Top-N（每组前 N 名）或需要多个独立查询时，不得自行猜测或静默降级返回全量，必须在 clarification 中说明原因并请求用户澄清或拆分需求；正常可执行且口径明确的查询时 clarification 必须为空字符串。"
                        f"\n结构：{json.dumps(schema, ensure_ascii=False)}"),
                    HumanMessage(content=scope.question),
                ]
                for attempt in range(2):
                    contract = await _structured(QueryContract, contract_messages)
                    scope.response_mode = contract.response_mode
                    if contract.clarification:
                        break
                    try:
                        validate_contract(scope.question, contract, schema)
                        break
                    except Exception as exc:
                        if attempt == 1:
                            raise
                        err_text = str(exc)
                        retry_hint = (
                            f"口径核验提示：{err_text}。请直接将可选口径写入 clarification 字段向用户澄清，不要强行猜测排序指标。"
                            if "clarification" in err_text or "澄清" in err_text
                            else f"查询口径表达式校验失败：{err_text}。请修正口径并确保所有 SQL 条件表达式语法合法、引号成对闭合；若可修正为合法查询，clarification 必须严格保持为空字符串 \"\"，严禁在 clarification 中写修改说明。"
                        )
                        contract_messages.extend([
                            AIMessage(content=contract.model_dump_json()),
                            HumanMessage(content=retry_hint),
                        ])
                monitor._emit("database_contract", "已固定数据库查询口径", {"question": scope.question, "contract": contract.model_dump()})
                if contract.clarification:
                    scope.status = "refused"
                    scope.answer = contract.clarification
                    scope.result = json.dumps({"status": "refused", "clarification": contract.clarification}, ensure_ascii=False)
                else:
                    messages = [SystemMessage(content="生成一条 MySQL SELECT，严格遵守固定口径，禁止改变筛选、分组或排序；只返回 SQLDraft。"
                        f"\n结构：{json.dumps(schema, ensure_ascii=False)}\n固定口径：{contract.model_dump_json()}"), HumanMessage(content=scope.question)]
                    for attempt in range(2):
                        draft = await _structured(SQLDraft, messages)
                        try:
                            sql = validate_query(draft.sql, contract, schema)
                            break
                        except ValueError as exc:
                            if attempt == 1:
                                raise
                            messages.extend([AIMessage(content=draft.sql), HumanMessage(content=str(exc) + "。只修正 SQL，不得改变固定口径。")])
                    monitor.report_tool("数据库表数据查询工具：execute_sql_query", {"query": sql})
                    columns, rows, truncated = await asyncio.to_thread(execute_database_query, sql)
                    scope.result = _result_files(scope, sql, columns, rows, truncated)
            except Exception as exc:
                scope.answer = f"数据库查询失败：{exc}"
                scope.result = json.dumps({"status": "failed", "error": str(exc), "instruction": "本次查询已停止，不要反复委派或声称查到数据。"}, ensure_ascii=False)
            scope.persist()
    return {"messages": [AIMessage(content=scope.result)]}
