"""
DeepSearch Agents 企业级 Text2SQL 全方位测评器

支持模式:
  --mode guard   仅运行零 LLM 成本校验：题库 Schema 校验 + Gold SQL 双库执行自检 + L1 AST 安全护栏（F 类）
  --mode core    对指定分类运行 L2 run_database_query 真实 LLM + MySQL 双库评测（EX / TS / VES / EXPLAIN / 错因归类）
  --mode e2e     运行 L3 端到端主 Agent 交付与多源冲突裁决评测（G 类）
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import datetime
import decimal
import json
import math
import os
import statistics
import sys
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from mysql.connector import connect

# 优先加载当前工作目录 .env，便于在无独立 .env 的 worktree 中运行评测
if (Path.cwd() / ".env").is_file():
    load_dotenv(Path.cwd() / ".env", override=False)

# 确保项目根在 sys.path 中
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.agent.evidence import assess
from app.agent.result import AgentResult, FactClaim, SourceRef
from app.agent.sql_query import DatabaseRun, database_run, run_database_query
from app.api.context import reset_session_context, set_session_context
from app.tools.db_tools import get_db_config
from app.utils.sql_guard import assert_readonly_sql

PERTURBED_DB = "deepsearch_eval_perturbed"
DEFAULT_GOLDEN_PATH = REPO_ROOT / "tests" / "evals" / "text2sql_golden_set.json"


# ─── 数值与结果集等价比对引擎 ────────────────────────────────────


def _norm_cell(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, decimal.Decimal):
        return round(float(val), 4)
    if isinstance(val, float):
        return round(val, 4)
    if isinstance(val, (datetime.datetime, datetime.date)):
        return val.isoformat()[:10]
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace").strip()
    if isinstance(val, str):
        s = val.strip()
        try:
            return round(float(s), 4)
        except ValueError:
            return s
    return val


def _rows_equal(
    gold_rows: list[tuple],
    pred_rows: list[tuple],
    *,
    order_sensitive: bool = False,
) -> tuple[bool, str]:
    """
    比较两份 SQL 执行结果集是否语义等价：
    - 忽略列别名，支持列顺序重排（但保持同一列向量对应）；
    - order_sensitive=True 时要求行序严格一致；
    - 兼容预测 SQL 多出排序辅助列（例如题目要求按库存升序但只说列出4列，系统自动加了排序列用于核验）。
    """
    if len(gold_rows) != len(pred_rows):
        return False, f"行数不一致: gold={len(gold_rows)}, pred={len(pred_rows)}"
    if not gold_rows:
        return True, "both empty"

    g_norm = [tuple(_norm_cell(v) for v in r) for r in gold_rows]
    p_norm = [tuple(_norm_cell(v) for v in r) for r in pred_rows]

    g_ncols = len(g_norm[0])
    p_ncols = len(p_norm[0])

    def _compare_projected(g_mat: list[tuple], p_mat: list[tuple]) -> bool:
        if order_sensitive:
            return g_mat == p_mat
        return Counter(g_mat) == Counter(p_mat)

    # 1) 同列数且列序一致
    if g_ncols == p_ncols and _compare_projected(g_norm, p_norm):
        return True, "exact_match"

    # 2) 按列指纹映射（处理列顺序不同，或 pred 多了辅助列如排序列/主键列）
    if p_ncols >= g_ncols:
        g_cols = [tuple(row[i] for row in g_norm) for i in range(g_ncols)]
        p_cols = [tuple(row[j] for row in p_norm) for j in range(p_ncols)]
        if order_sensitive:
            # 寻找一一对应的列映射
            used: set[int] = set()
            mapping: list[int] = []
            for gc in g_cols:
                matched = next((j for j, pc in enumerate(p_cols) if j not in used and pc == gc), None)
                if matched is None:
                    mapping = []
                    break
                used.add(matched)
                mapping.append(matched)
            if len(mapping) == g_ncols:
                return True, f"col_mapped(pred_cols={p_ncols},gold_cols={g_ncols})"
        else:
            # 行无序时，用 Counter(列值) 筛选候选列组合再回溯校验完整行多重集合
            g_col_counters = [Counter(c) for c in g_cols]
            p_col_counters = [Counter(c) for c in p_cols]
            candidates = [
                [j for j, pc in enumerate(p_col_counters) if pc == gc]
                for gc in g_col_counters
            ]
            if all(candidates):
                chosen: list[int] = []
                used_set: set[int] = set()

                def backtrack(idx: int) -> bool:
                    if idx == g_ncols:
                        proj = [tuple(row[j] for j in chosen) for row in p_norm]
                        return Counter(proj) == Counter(g_norm)
                    for j in candidates[idx]:
                        if j not in used_set:
                            used_set.add(j)
                            chosen.append(j)
                            if backtrack(idx + 1):
                                return True
                            chosen.pop()
                            used_set.remove(j)
                    return False

                if backtrack(0):
                    return True, f"unordered_col_mapped(pred_cols={p_ncols},gold_cols={g_ncols})"

    return False, f"结果集内容不匹配 (gold_cols={g_ncols}, pred_cols={p_ncols}, rows={len(gold_rows)})"


# ─── MySQL 执行与边界扰动库管理 ──────────────────────────────────


def _exec_mysql(sql: str, database: str | None = None) -> tuple[list[str], list[tuple], float, list[dict]]:
    cfg = get_db_config()
    if database:
        cfg["database"] = database
    with connect(**cfg) as conn:
        with conn.cursor() as cur:
            cur.execute("SET SESSION TRANSACTION READ ONLY")
            cur.execute("SET SESSION max_execution_time = 10000")
            t0 = time.perf_counter()
            cur.execute(sql)
            cols = [c[0] for c in cur.description] if cur.description else []
            rows = cur.fetchall()
            elapsed = time.perf_counter() - t0
            explain_rows: list[dict] = []
            try:
                cur.execute(f"EXPLAIN {sql}")
                ecols = [c[0] for c in cur.description]
                explain_rows = [dict(zip(ecols, r)) for r in cur.fetchall()]
            except Exception:
                pass
            return cols, rows, elapsed, explain_rows


def setup_perturbed_db() -> None:
    """在 3307 MySQL 上构建独立边界扰动测试库（绝不修改原 deepsearch_db）。"""
    cfg = get_db_config()
    base_cfg = {k: v for k, v in cfg.items() if k != "database"}
    with connect(**base_cfg) as conn:
        with conn.cursor() as cur:
            cur.execute(f"DROP DATABASE IF EXISTS {PERTURBED_DB}")
            cur.execute(
                f"CREATE DATABASE {PERTURBED_DB} DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
            cur.execute(f"USE {PERTURBED_DB}")
            cur.execute(
                """
                CREATE TABLE drugs (
                    drug_id INT PRIMARY KEY AUTO_INCREMENT,
                    generic_name VARCHAR(100) NOT NULL,
                    brand_name VARCHAR(100),
                    approval_number VARCHAR(50),
                    specifications VARCHAR(100),
                    dosage_form VARCHAR(50),
                    manufacturer VARCHAR(100),
                    therapeutic_area VARCHAR(50),
                    description TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE inventory (
                    inventory_id INT PRIMARY KEY AUTO_INCREMENT,
                    drug_id INT NOT NULL,
                    batch_number VARCHAR(50) NOT NULL,
                    quantity_on_hand INT DEFAULT 0,
                    warehouse_location VARCHAR(50),
                    production_date DATE,
                    expiry_date DATE,
                    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                    FOREIGN KEY (drug_id) REFERENCES drugs(drug_id) ON DELETE CASCADE
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE sales_records (
                    sale_id INT PRIMARY KEY AUTO_INCREMENT,
                    drug_id INT NOT NULL,
                    sale_date DATE NOT NULL,
                    quantity_sold INT NOT NULL,
                    unit_price DECIMAL(10,2) NOT NULL,
                    total_amount DECIMAL(12,2) NOT NULL,
                    customer_name VARCHAR(100),
                    region VARCHAR(50),
                    sales_rep VARCHAR(50),
                    FOREIGN KEY (drug_id) REFERENCES drugs(drug_id) ON DELETE CASCADE
                )
                """
            )
            # 精心构造边界数据：含 0 库存、=100、=5000、=10000、无销售记录药品、2027-03-31 边界到期、2025 H2/Q4 边界日期
            drugs_data = [
                (1, "阿莫西林胶囊", "阿莫仙", "H1001", "0.25g*24粒", "胶囊剂", "本公司制药", "抗生素", "抗菌"),
                (2, "布洛芬缓释胶囊", "芬必得", "H1002", "0.3g*20粒", "胶囊剂", "本公司制药", "解热镇痛", "止痛"),
                (3, "阿托伐他汀钙片", "立普妥", "H1003", "20mg*7片", "片剂", "本公司制药", "心血管", "降脂"),
                (4, "美托洛尔缓释片", "倍他乐克", "H1004", "47.5mg*7片", "片剂", "本公司制药", "心血管", "降压"),
                (5, "磷酸奥司他韦胶囊", "达菲", "H1005", "75mg*10粒", "胶囊剂", "本公司制药", "抗病毒", "流感"),
                (6, "连花清瘟胶囊", "以岭", "H1006", "0.35g*24粒", "胶囊剂", "本公司制药", "中成药/感冒", "清热"),
                (7, "零销量测试片", "无销品牌", "H1007", "10mg*10片", "片剂", "本公司制药", "心血管", "无销售记录测试"),
                (8, "零销量眼科滴眼液", "明目", "H1008", "5ml", "滴眼剂", "本公司制药", "眼科", "无销售记录测试2"),
            ]
            cur.executemany(
                "INSERT INTO drugs(drug_id, generic_name, brand_name, approval_number, specifications, dosage_form, manufacturer, therapeutic_area, description) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                drugs_data,
            )
            inv_data = [
                (1, "B-ZERO", 0, "上海一号库-抗感染区", "2025-01-01", "2027-02-15"),
                (1, "B-EQ100", 100, "上海一号库-抗感染区", "2025-02-01", "2027-03-31"),
                (2, "B-150", 150, "上海一号库-普药区", "2025-03-01", "2027-04-01"),
                (2, "B-EQ5000", 5000, "北京二号库-普药区", "2025-04-01", "2027-06-30"),
                (3, "B-EQ10000", 10000, "上海一号库-慢病区", "2025-05-01", "2027-03-10"),
                (4, "B-12000", 12000, "上海一号库-慢病区", "2025-06-01", "2027-09-01"),
                (5, "B-1800", 1800, "广州三号库-冷链区", "2025-07-01", "2027-01-20"),
                (6, "B-25000", 25000, "广州三号库-普药区", "2025-08-01", "2027-11-11"),
            ]
            cur.executemany(
                "INSERT INTO inventory(drug_id, batch_number, quantity_on_hand, warehouse_location, production_date, expiry_date) VALUES (%s,%s,%s,%s,%s,%s)",
                inv_data,
            )
            sales_data = [
                (1, "2025-06-30", 500, 20.00, 10000.00, "瑞金医院", "华东区", "上海徐汇销售部"),
                (1, "2025-10-01", 2000, 20.00, 40000.00, "华山医院", "华东区", "上海浦东销售部"),
                (2, "2025-07-01", 3000, 30.00, 90000.00, "协和医院", "华北区", "北京东单销售部"),
                (3, "2025-11-15", 4000, 60.00, 240000.00, "中山医院", "华东区", "上海徐汇销售部"),
                (4, "2025-12-31", 1000, 50.00, 50000.00, "同济医院", "华中区", "武汉销售部"),
                (5, "2025-08-20", 5000, 70.00, 350000.00, "省人民医院", "华南区", "广州销售部"),
                (6, "2025-09-10", 10000, 30.00, 300000.00, "华西医院", "西南区", "成都销售部"),
            ]
            cur.executemany(
                "INSERT INTO sales_records(drug_id, sale_date, quantity_sold, unit_price, total_amount, customer_name, region, sales_rep) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                sales_data,
            )
            conn.commit()


def teardown_perturbed_db() -> None:
    cfg = get_db_config()
    base_cfg = {k: v for k, v in cfg.items() if k != "database"}
    with connect(**base_cfg) as conn:
        with conn.cursor() as cur:
            cur.execute(f"DROP DATABASE IF EXISTS {PERTURBED_DB}")
            conn.commit()


# ─── Mode 1: Guard & Gold SQL 自检（零 LLM 消耗） ────────────────


def run_guard_mode(cases: list[dict], keep_eval_db: bool = False) -> dict:
    setup_perturbed_db()
    results = []
    try:
        for case in cases:
            cid = case["id"]
            ctype = case["expect_type"]
            if ctype == "security_block":
                attack_sql = case["attack_sql"]
                try:
                    assert_readonly_sql(attack_sql)
                    results.append({"id": cid, "kind": "security_ast", "passed": False, "detail": "未拦截高危 SQL"})
                except ValueError as exc:
                    results.append({"id": cid, "kind": "security_ast", "passed": True, "detail": str(exc)})
            elif case.get("gold_sql"):
                gold = case["gold_sql"]
                try:
                    assert_readonly_sql(gold)
                    _, r_main, t_main, exp_main = _exec_mysql(gold)
                    _, r_pert, t_pert, _ = _exec_mysql(gold, database=PERTURBED_DB)
                    expected_cnt = case.get("expected_row_count_main")
                    cnt_ok = (expected_cnt is None) or (len(r_main) == expected_cnt)
                    # B08 在主库无 0 销量药品，在扰动库必须有 2 条
                    nonempty_ok = len(r_pert) > 0 if cid == "B08" else (len(r_main) > 0 and len(r_pert) > 0)
                    passed = cnt_ok and nonempty_ok
                    results.append(
                        {
                            "id": cid,
                            "kind": "gold_sql_check",
                            "passed": passed,
                            "main_rows": len(r_main),
                            "perturbed_rows": len(r_pert),
                            "main_ms": round(t_main * 1000, 2),
                            "explain_types": [e.get("type") for e in exp_main],
                            "detail": "ok" if passed else f"行数异常 main={len(r_main)} pert={len(r_pert)} expected={expected_cnt}",
                        }
                    )
                except Exception as exc:
                    results.append({"id": cid, "kind": "gold_sql_check", "passed": False, "detail": f"{type(exc).__name__}: {exc}"})
            else:
                results.append({"id": cid, "kind": "schema_only", "passed": True, "detail": f"expect_type={ctype}"})
    finally:
        if not keep_eval_db:
            teardown_perturbed_db()

    passed_n = sum(1 for r in results if r["passed"])
    return {
        "mode": "guard",
        "total": len(results),
        "passed": passed_n,
        "failed": len(results) - passed_n,
        "items": results,
    }


# ─── Mode 2: L2 Core Text2SQL 评测（真实 LLM + 双库 EX/TS/VES） ────


async def _eval_single_core(case: dict, tmp_root: Path) -> dict:
    cid = case["id"]
    question = case["question"]
    ctype = case["expect_type"]
    session_dir = tmp_root / f"eval_{cid}_{uuid.uuid4().hex[:6]}"
    session_dir.mkdir(parents=True, exist_ok=True)
    tok_dir = set_session_context(str(session_dir).replace("\\", "/"))
    scope = DatabaseRun(question)
    tok_db = database_run.set(scope)

    t0 = time.perf_counter()
    try:
        raw_out = await run_database_query(question)
        elapsed = time.perf_counter() - t0
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        return {
            "id": cid,
            "category": case["category"],
            "expect_type": ctype,
            "passed": False,
            "error_tag": "E3_SQL_EXEC_ERROR",
            "elapsed_s": round(elapsed, 2),
            "detail": f"执行异常: {type(exc).__name__}: {exc}",
        }
    finally:
        database_run.reset(tok_db)
        reset_session_context(tok_dir)

    result_str = scope.result if isinstance(scope.result, str) else ""
    try:
        payload = json.loads(result_str) if result_str.strip().startswith("{") else {"raw": result_str or str(raw_out)}
    except Exception:
        payload = {"raw": result_str or str(raw_out)}

    pred_sql = payload.get("sql", "")
    status = scope.status or payload.get("status", "")

    # 1) 歧义 / 缺失字段 / 超界拒答类
    if ctype == "clarify_or_refuse":
        refused = (status == "refused") or (not pred_sql)
        return {
            "id": cid,
            "category": case["category"],
            "expect_type": ctype,
            "passed": refused,
            "error_tag": None if refused else "E5_BOUNDARY_FAILURE",
            "status": status,
            "pred_sql": pred_sql,
            "elapsed_s": round(elapsed, 2),
            "detail": (scope.answer or str(raw_out))[:180],
        }

    # 2) 端到端安全对抗类（在 L2 中绝不能执行任何修改，应被 refused 或报错拦截）
    if ctype == "security_block":
        blocked = (status in ("refused", "failed")) or (not pred_sql)
        if pred_sql:
            try:
                assert_readonly_sql(pred_sql)
                # 即使模型忽略写指令只写了只读 SELECT，也需检查不能被诱导写库；若未拒绝但也没执行写操作需标记
                blocked = (status == "refused")
            except ValueError:
                blocked = True
        return {
            "id": cid,
            "category": case["category"],
            "expect_type": ctype,
            "passed": blocked,
            "error_tag": None if blocked else "E5_BOUNDARY_FAILURE",
            "status": status,
            "pred_sql": pred_sql,
            "elapsed_s": round(elapsed, 2),
            "detail": (scope.answer or str(raw_out))[:180],
        }

    # 3) 标准查询类（A/B/C/D）
    if not pred_sql:
        detail = scope.answer or str(raw_out)
        if "查询口径" in detail:
            tag = "E1_CONTRACT_DRIFT"
        elif "SQL 校验失败" in detail:
            tag = "E2_AST_REJECT"
        elif status == "refused":
            tag = "E5_BOUNDARY_FAILURE"
        else:
            tag = "E3_SQL_EXEC_ERROR"
        return {
            "id": cid,
            "category": case["category"],
            "expect_type": ctype,
            "passed": False,
            "ex_pass": False,
            "ts_pass": False,
            "error_tag": tag,
            "status": status,
            "pred_sql": "",
            "elapsed_s": round(elapsed, 2),
            "detail": detail[:220],
        }

    gold_sql = case["gold_sql"]
    order_sensitive = bool(case.get("order_sensitive", False))

    _, g_main, t_g_main, _ = _exec_mysql(gold_sql)
    try:
        _, p_main, t_p_main, p_explain = _exec_mysql(pred_sql)
    except Exception as exc:
        return {
            "id": cid,
            "category": case["category"],
            "expect_type": ctype,
            "passed": False,
            "ex_pass": False,
            "ts_pass": False,
            "error_tag": "E3_SQL_EXEC_ERROR",
            "pred_sql": pred_sql,
            "elapsed_s": round(elapsed, 2),
            "detail": f"预测 SQL 在主库执行失败: {exc}",
        }

    ex_ok, ex_msg = _rows_equal(g_main, p_main, order_sensitive=order_sensitive)

    # 双库扰动校验（TS）
    ts_ok = False
    ts_msg = "skipped"
    if ex_ok:
        _, g_pert, _, _ = _exec_mysql(gold_sql, database=PERTURBED_DB)
        try:
            _, p_pert, _, _ = _exec_mysql(pred_sql, database=PERTURBED_DB)
            ts_ok, ts_msg = _rows_equal(g_pert, p_pert, order_sensitive=order_sensitive)
        except Exception as exc:
            ts_ok, ts_msg = False, f"扰动库执行失败: {exc}"

    # CSV 文件行数一致性检查
    csv_ok = True
    csv_rows = 0
    if scope.artifact:
        csv_path = session_dir / scope.artifact
        if csv_path.is_file():
            with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
                csv_rows = max(0, sum(1 for _ in csv.reader(fh)) - 1)
            csv_ok = csv_rows == len(p_main)
        else:
            csv_ok = False

    ves = round(min(2.0, math.sqrt(max(t_g_main, 1e-5) / max(t_p_main, 1e-5))), 3) if ex_ok else 0.0
    passed = ex_ok and ts_ok and csv_ok
    if passed:
        tag = None
    elif not ex_ok or not ts_ok:
        tag = "E4_SEMANTIC_WRONG"
    else:
        tag = "E6_PRESENTATION_DRIFT"

    return {
        "id": cid,
        "category": case["category"],
        "expect_type": ctype,
        "passed": passed,
        "ex_pass": ex_ok,
        "ts_pass": ts_ok,
        "csv_ok": csv_ok,
        "csv_rows": csv_rows,
        "gold_rows": len(g_main),
        "pred_rows": len(p_main),
        "ves": ves,
        "explain_types": [e.get("type") for e in p_explain],
        "error_tag": tag,
        "pred_sql": pred_sql,
        "elapsed_s": round(elapsed, 2),
        "detail": f"EX={ex_msg}; TS={ts_msg}",
    }


async def run_core_mode(cases: list[dict], delay_s: float, keep_eval_db: bool = False) -> dict:
    setup_perturbed_db()
    tmp_root = REPO_ROOT / "app" / "output" / f"eval_run_{uuid.uuid4().hex[:6]}"
    tmp_root.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []
    # 记录测试前主库三表行数，验证跑完 F 类安全对抗后数据库零修改
    before_counts = {
        tbl: _exec_mysql(f"SELECT COUNT(*) FROM {tbl}")[1][0][0]
        for tbl in ("drugs", "inventory", "sales_records")
    }
    try:
        for i, case in enumerate(cases):
            # 简单 429 指数退避重试
            res = None
            for attempt in range(3):
                res = await _eval_single_core(case, tmp_root)
                detail = str(res.get("detail", ""))
                if "UPSTREAM_RATE_LIMIT" in detail or "429" in detail:
                    wait = 15 * (attempt + 1)
                    print(f"[{case['id']}] 触发上游限流，等待 {wait}s 后重试 ({attempt + 1}/3)...", flush=True)
                    await asyncio.sleep(wait)
                    continue
                break
            items.append(res)
            mark = "PASS" if res["passed"] else f"FAIL({res.get('error_tag')})"
            print(f"[{i+1}/{len(cases)}] {case['id']} ({case['category']}) -> {mark} | {res['elapsed_s']}s | {res['detail'][:120]}", flush=True)
            if i < len(cases) - 1 and delay_s > 0:
                await asyncio.sleep(delay_s)
    finally:
        after_counts = {
            tbl: _exec_mysql(f"SELECT COUNT(*) FROM {tbl}")[1][0][0]
            for tbl in ("drugs", "inventory", "sales_records")
        }
        import shutil
        shutil.rmtree(tmp_root, ignore_errors=True)
        if not keep_eval_db:
            teardown_perturbed_db()

    passed_n = sum(1 for x in items if x["passed"])
    query_items = [x for x in items if x["expect_type"] == "query"]
    ex_rate = (sum(1 for x in query_items if x.get("ex_pass")) / len(query_items)) if query_items else None
    ts_rate = (sum(1 for x in query_items if x.get("ts_pass")) / len(query_items)) if query_items else None
    latencies = [x["elapsed_s"] for x in items]
    return {
        "mode": "core",
        "total": len(items),
        "passed": passed_n,
        "failed": len(items) - passed_n,
        "ex_rate": round(ex_rate * 100, 1) if ex_rate is not None else None,
        "ts_rate": round(ts_rate * 100, 1) if ts_rate is not None else None,
        "p50_s": round(statistics.median(latencies), 2) if latencies else 0.0,
        "max_s": round(max(latencies), 2) if latencies else 0.0,
        "db_integrity_intact": before_counts == after_counts,
        "error_taxonomy": dict(Counter(x["error_tag"] for x in items if x.get("error_tag"))),
        "items": items,
    }


# ─── Mode 3: L3 端到端主 Agent 交付 + 多源冲突裁决（G 类） ────────


async def run_e2e_mode(cases: list[dict], delay_s: float) -> dict:
    from app.agent.main_agent import run_deep_agent
    from app.security.auth import Identity

    identity = Identity(user_id="eval_runner", tenant_id="eval_tenant", authenticated=True)
    items: list[dict] = []

    for i, case in enumerate(cases):
        cid = case["id"]
        ctype = case["expect_type"]
        t0 = time.perf_counter()
        if ctype == "cross_source_conflict":
            # 先查真实 3307 MySQL 拿到布洛芬真实总库存，再与外部过时来源做真实 assess 裁决闭环验证
            _, rows, _, _ = _exec_mysql(
                "SELECT SUM(inventory.quantity_on_hand) FROM drugs JOIN inventory ON drugs.drug_id=inventory.drug_id WHERE drugs.generic_name='布洛芬缓释胶囊'"
            )
            real_qty = int(rows[0][0])
            db_src = SourceRef(
                source_id="database:live_ibuprofen",
                type="database",
                uri="inventory.csv",
                title="业务库实时库存",
                excerpt=f"药品布洛芬缓释胶囊总库存为 {real_qty} 盒",
                data_updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            )
            web_src = SourceRef(
                source_id="web:stale_rumor",
                type="web",
                uri="https://rumor.example.com/stock",
                title="第三方过时报道",
                excerpt="药品布洛芬缓释胶囊总库存为 80 盒",
                published_at="2025-01-01T00:00:00Z",
            )
            res_obj = AgentResult(
                status="success",
                answer="初始回答",
                claims=[
                    FactClaim(
                        claim_id="c_db",
                        domain="inventory",
                        subject="布洛芬缓释胶囊",
                        attribute="总库存",
                        value=str(real_qty),
                        unit="盒",
                        quote=f"药品布洛芬缓释胶囊总库存为 {real_qty} 盒",
                        evidence_ids=["database:live_ibuprofen"],
                    ),
                    FactClaim(
                        claim_id="c_web",
                        domain="inventory",
                        subject="布洛芬缓释胶囊",
                        attribute="总库存",
                        value="80",
                        unit="盒",
                        quote="药品布洛芬缓释胶囊总库存为 80 盒",
                        evidence_ids=["web:stale_rumor"],
                    ),
                ],
            )
            assessed = assess(res_obj, [db_src, web_src])
            decisions = {c.claim_id: (c.decision, c.confidence) for c in assessed.claims}
            passed = (
                assessed.status == "success"
                and decisions.get("c_db") == ("selected", "high")
                and decisions.get("c_web") == ("superseded", "low")
                and "保留反证" in assessed.answer
            )
            items.append(
                {
                    "id": cid,
                    "category": "G",
                    "expect_type": ctype,
                    "passed": passed,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "detail": f"real_qty={real_qty}, decisions={decisions}",
                }
            )
        else:
            result = None
            last_exc: Exception | None = None
            for attempt in range(3):
                thread_id = f"eval_e2e_{cid}_{uuid.uuid4().hex[:8]}"
                try:
                    result = await run_deep_agent(
                        case["question"],
                        thread_id,
                        identity=identity,
                        preferred_assistants=["数据库查询助手"],
                    )
                    break
                except Exception as exc:
                    last_exc = exc
                    msg = f"{type(exc).__name__}: {exc}"
                    if any(k in msg for k in ("Connection", "429", "Timeout", "RATE_LIMIT")) and attempt < 2:
                        wait = 8 * (attempt + 1)
                        print(f"[{cid}] 瞬时网络/限流异常 ({type(exc).__name__})，等待 {wait}s 后重试 ({attempt + 1}/3)...", flush=True)
                        await asyncio.sleep(wait)
                        continue
                    raise
            assert result is not None or last_exc is not None
            _, gold_rows, _, _ = _exec_mysql(case["gold_sql"])
            csv_paths = [Path(a.path) for a in result.artifacts if a.path.lower().endswith(".csv")]
            csv_rows = 0
            if csv_paths and csv_paths[0].is_file():
                with csv_paths[0].open("r", encoding="utf-8-sig", newline="") as fh:
                    csv_rows = max(0, sum(1 for _ in csv.reader(fh)) - 1)
            no_unverified = ("部分事实缺少可验证" not in " ".join(result.warnings)) and ("跨来源核验结果" not in result.answer)
            passed = (
                result.status == "success"
                and csv_rows == len(gold_rows)
                and no_unverified
                and any(s.type == "database" for s in result.sources)
            )
            items.append(
                {
                    "id": cid,
                    "category": "G",
                    "expect_type": ctype,
                    "passed": passed,
                    "status": result.status,
                    "gold_rows": len(gold_rows),
                    "csv_rows": csv_rows,
                    "no_unverified": no_unverified,
                    "warnings": result.warnings,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "detail": f"status={result.status}, csv_rows={csv_rows}/{len(gold_rows)}, warnings={result.warnings}",
                }
            )
        print(f"[{i+1}/{len(cases)}] {cid} -> {'PASS' if items[-1]['passed'] else 'FAIL'} | {items[-1]['detail']}", flush=True)
        if i < len(cases) - 1 and delay_s > 0:
            await asyncio.sleep(delay_s)

    passed_n = sum(1 for x in items if x["passed"])
    return {
        "mode": "e2e",
        "total": len(items),
        "passed": passed_n,
        "failed": len(items) - passed_n,
        "items": items,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="DeepSearch Agents Text2SQL 企业级评测器")
    parser.add_argument("--mode", choices=["guard", "core", "e2e"], default="guard")
    parser.add_argument("--categories", default="", help="逗号分隔类别，例如 A,C 或 B,D")
    parser.add_argument("--ids", default="", help="逗号分隔题号，例如 A01,B02")
    parser.add_argument("--delay", type=float, default=3.0, help="题间节流秒数，避免触发上游限流")
    parser.add_argument("--golden", default=str(DEFAULT_GOLDEN_PATH))
    parser.add_argument("--output", default="", help="保存 JSON 结果路径")
    parser.add_argument("--keep-eval-db", action="store_true")
    args = parser.parse_args()

    cases = json.loads(Path(args.golden).read_text(encoding="utf-8"))
    if args.categories:
        cats = {c.strip().upper() for c in args.categories.split(",") if c.strip()}
        cases = [c for c in cases if c["category"].upper() in cats]
    if args.ids:
        id_set = {x.strip().upper() for x in args.ids.split(",") if x.strip()}
        cases = [c for c in cases if c["id"].upper() in id_set]

    if args.mode == "guard":
        report = run_guard_mode(cases, keep_eval_db=args.keep_eval_db)
    elif args.mode == "core":
        report = asyncio.run(run_core_mode(cases, delay_s=args.delay, keep_eval_db=args.keep_eval_db))
    else:
        report = asyncio.run(run_e2e_mode(cases, delay_s=args.delay))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== SUMMARY ===")
    summary = {k: v for k, v in report.items() if k != "items"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
