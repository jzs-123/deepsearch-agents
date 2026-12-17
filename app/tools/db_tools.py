"""
MySQL 数据库查询工具模块

封装数据库查询助手使用的三个 LangChain 工具：
list_sql_tables 用于发现真实表名，get_table_data 用于预览字段和样例数据，
execute_sql_query 用于在确认结构后执行自定义查询。
"""

import csv
import io
import os
import time
import warnings
from threading import Lock

from dotenv import load_dotenv
from langchain_core.tools import tool
from mysql.connector import Error, connect
from sqlglot import exp, parse_one

from app.api.monitor import monitor
from app.core.config import settings
from app.utils.sql_guard import assert_readonly_sql, validate_identifier

load_dotenv()


# 集中读取数据库配置，后续三个工具都复用这份连接参数
def get_db_config():
    """
    从环境变量读取 MySQL 连接配置

    所有数据库工具都通过此函数拿到同一份连接参数，避免每个工具重复读取环境变量
    :return: mysql.connector.connect 可直接使用的连接参数
    """
    config = {
        "host": os.getenv("MYSQL_HOST", settings.mysql_host),
        "port": int(os.getenv("MYSQL_PORT", str(settings.mysql_port))),
        "user": os.getenv("MYSQL_USER"),
        "password": os.getenv("MYSQL_PASSWORD"),
        "database": os.getenv("MYSQL_DATABASE"),
        "charset": os.getenv("MYSQL_CHARSET", settings.mysql_charset),
        "collation": os.getenv("MYSQL_COLLATION", settings.mysql_collation),
        "autocommit": True,
        "connection_timeout": 8,
        "sql_mode": os.getenv("MYSQL_SQL_MODE", settings.mysql_sql_mode),
    }

    # 去掉未配置的可选项，避免把 None 传给 mysql.connector 造成连接参数异常
    config = {k: v for k, v in config.items() if v is not None}

    # user/password/database 是本教程工具能正常查询业务库的最小必要配置
    required_keys = ["user", "password", "database"]
    missing_keys = [k for k in required_keys if k not in config]
    if missing_keys:
        raise ValueError(f"缺失数据库核心配置：{', '.join(missing_keys)}")

    return config


_schema_cache = {}
_schema_lock = Lock()


def get_database_schema() -> dict:
    """缓存五分钟的字段结构；不读取业务样例或缓存查询结果。"""
    config = get_db_config()
    key = tuple(sorted(config.items()))
    with _schema_lock:
        cached = _schema_cache.get(key)
        if cached and time.monotonic() - cached[0] < 300:
            return cached[1]
        monitor.report_tool("数据库结构查询工具：get_database_schema", {})
        with connect(**config) as conn:
            with conn.cursor() as cursor:
                cursor.execute("SELECT TABLE_NAME,COLUMN_NAME,DATA_TYPE FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=%s ORDER BY TABLE_NAME,ORDINAL_POSITION", (config["database"],))
                schema = {}
                for table, column, data_type in cursor.fetchall():
                    schema.setdefault(table, {})[column] = data_type
        if not schema:
            raise ValueError("业务库没有可用的表结构")
        _schema_cache[key] = (time.monotonic(), schema)
        return schema


def execute_database_query(query: str):
    """已通过口径校验的查询；限制只读事务、执行时间和取数，原始结果不交给模型重写。"""
    query = assert_readonly_sql(query)
    with connect(**get_db_config()) as conn:
        with conn.cursor() as cursor:
            cursor.execute("SET SESSION TRANSACTION READ ONLY")
            cursor.execute("SET SESSION max_execution_time = 10000")
            tree = parse_one(query, read="mysql")
            if isinstance(tree, exp.Select) and not tree.args.get("limit"):
                tree = tree.limit(10001)
            cursor.execute(tree.sql(dialect="mysql"))
            columns = [column[0] for column in cursor.description]
            rows = cursor.fetchall()
            return columns, rows[:10000], len(rows) > 10000


@tool
def list_sql_tables() -> str:
    """
    查询当前数据库中所有可用表

    作用：让模型先识别真实可用的表名，方便后续预览表结构和编写自定义 SQL。
    :return: 有表：可用的表有：表1,表2,表3...
             没有表：没有可用的表
             出现异常：查询出现异常：异常信息
    """

    # 埋点：工具一被调用，前端可以展示当前正在查询数据库表名
    monitor.report_tool(tool_name="数据库表名查询工具：list_sql_tables", args={})

    # 加载数据库连接信息
    config = get_db_config()

    # MySQL 查询的固定步骤：
    # 1. 创建连接
    # 2. 创建 cursor
    # 3. 执行 SQL
    # 4. 获取返回结果
    # 5. 释放连接和 cursor 资源
    # 这里捕获异常并返回中文提示，避免工具报错直接中断 Agent 执行链路
    try:
        # 使用 with 管理连接和游标，查询结束后自动释放数据库资源
        with connect(**config) as conn:
            with conn.cursor() as cursor:
                sql = "SHOW TABLES"
                cursor.execute(sql)

                # SHOW TABLES 返回形如：[("drugs",), ("inventory",), ("sales_records",)]
                tables = cursor.fetchall()
                if not tables:
                    return "没有可用的表"

                # 取每个元组的第一个元素，拼成模型容易阅读的表名列表
                table_names = [table[0] for table in tables]
                return f"可用的表有：{', '.join(table_names)}"
    except Error as e:
        return f"查询出现异常：{str(e)}"


@tool
def get_table_data(table_name) -> str:
    """
    查询指定表的前 100 行数据

    当前工具调用之前，应先调用 list_sql_tables 完成表名校验。
    此工具的作用：
    1. 完成单表样例数据查询
    2. 为多表查询提供表结构信息和数据格式参考
    :param table_name: 表名
    :return: CSV 格式数据
             1. 第一行是列信息，列之间使用英文逗号分隔
             2. 第二行开始是表数据，值之间也使用英文逗号分隔
             3. 行和行之间使用 \n 分隔
             4. 至多查询 100 条表数据
             例如：
                id,name,age\n -> 列头
                1,张三,18\n
                1,张三,18\n
                1,张三,18\n -> 至多查询 100 条
    """
    # 埋点：工具二被调用，前端可以展示当前正在预览哪张表
    monitor.report_tool(
        tool_name="数据库表数据查询工具：get_table_data",
        args={"table_name": table_name},
    )

    # 获取数据库参数
    config = get_db_config()

    # 查询流程同样是：连接 -> cursor -> 执行 SQL -> 获取列信息和数据 -> 自动释放资源
    try:
        # ★ 安全加固:表名做标识符白名单校验,杜绝拼接注入
        table_name = validate_identifier(table_name)
        with connect(**config) as conn:
            with conn.cursor() as cursor:
                sql = f"SELECT * FROM {table_name} LIMIT 100"
                cursor.execute(sql)

                # cursor.description 保存查询结果的列元信息
                # 例如：[("id", ...), ("name", ...), ("age", ...)]
                # 如果 SQL 没有结果集，description 可能为 None
                description = cursor.description
                if not description:
                    return f"数据表 {table_name} 暂无数据。"

                # 只取每个列信息元组的第一个元素，也就是列名
                # 例如：["id", "name", "age"]
                columns = [desc[0] for desc in description]

                # fetchall 返回表数据，形如：[(1, "张三", 18), (2, "李四", 20)]
                rows = cursor.fetchall()

                # 把每一行数据从元组转成 CSV 行文本
                # 例如：(1, "张三", 18) -> "1,张三,18"
                results = [",".join(map(str, row)) for row in rows]

                # columns 组成 CSV 头部，rows 组成 CSV 数据体
                # 最终返回：
                # id,name,age
                # 1,张三,18
                header_str = ",".join(columns)
                data_str = "\n".join(results)
                return f"{header_str}\n{data_str}"
    except Error as e:
        return f"查询出现异常：{str(e)}"


@tool
def execute_sql_query(query) -> str:
    """
    [已弃用] 执行自定义 SQL 查询（仅保留向后兼容，生产请走 database_query_agent / execute_database_query）。

    已补充只读事务、10s 执行超时与 1000 行上限防护。
    :param query: 要执行的自定义 SQL 语句
    :return: CSV 格式数据
    """
    warnings.warn(
        "execute_sql_query 已弃用，请改用受口径校验保护的 execute_database_query。",
        DeprecationWarning,
        stacklevel=2,
    )
    monitor.report_tool(
        tool_name="数据库表数据查询工具：execute_sql_query", args={"query": query}
    )

    config = get_db_config()

    try:
        query = assert_readonly_sql(query)
        tree = parse_one(query, read="mysql")
        if isinstance(tree, exp.Select) and not tree.args.get("limit"):
            tree = tree.limit(1000)
        safe_sql = tree.sql(dialect="mysql")
        with connect(**config) as conn:
            with conn.cursor() as cursor:
                cursor.execute("SET SESSION TRANSACTION READ ONLY")
                cursor.execute("SET SESSION max_execution_time = 10000")
                cursor.execute(safe_sql)

                description = cursor.description
                if not description:
                    return f"执行自定义 SQL 语句没有查询结果，SQL 为：{safe_sql}"
                columns = [desc[0] for desc in description]
                rows = cursor.fetchall()
                buf = io.StringIO()
                writer = csv.writer(buf, lineterminator="\n")
                writer.writerow(columns)
                writer.writerows(rows)
                return buf.getvalue().rstrip("\n")
    except (Error, ValueError) as e:
        return f"查询出现异常：{str(e)}"


if __name__ == "__main__":
    # 本地调试入口：直接运行本文件可验证 .env 中的 MySQL 连接配置是否可用
    print(
        execute_sql_query.invoke(
            {
                "query": "SELECT * FROM `drugs` dgs join sales_records srd on dgs.drug_id = srd.drug_id"
            }
        )
    )
