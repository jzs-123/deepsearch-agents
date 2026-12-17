"""
SQL 安全防护模块

为数据库查询工具提供两道防线:
1. validate_identifier:表名/列名等标识符白名单校验,杜绝拼接注入
2. assert_readonly_sql:基于 sqlglot AST 仅放行单条只读查询语句,拦截 DML/DDL/管理/文件/加锁语句
"""

import re

from sqlglot import exp, parse
from sqlglot.errors import ParseError

# 标识符只允许字母、数字、下划线,兼容反引号包裹的合法表名
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_]+$")

# 顶层仅允许的只读 AST 语句类型（WITH CTE 归属 Select，EXPLAIN/DESC/DESCRIBE 归属 Describe）
_ALLOWED_ROOT_TYPES = (exp.Select, exp.Union, exp.Show, exp.Describe)

# 整棵语法树中任何位置都不允许出现的危险节点类型
_FORBIDDEN_NODE_TYPES = tuple(
    node
    for node in (
        getattr(exp, name, None)
        for name in (
            "Insert",
            "Update",
            "Delete",
            "Drop",
            "Alter",
            "Create",
            "Grant",
            "Revoke",
            "Transaction",
            "Commit",
            "Rollback",
            "Set",
            "SetItem",
            "Into",
            "Lock",
            "Merge",
            "TruncateTable",
            "LoadData",
            "RenameTable",
            "Pragma",
            "Attach",
            "Detach",
            "Command",
            "Copy",
            "Kill",
        )
    )
    if node is not None
)

# 危险函数黑名单（文件读取、延时攻击、系统执行等）
_FORBIDDEN_FUNCTIONS = frozenset(
    {
        "LOAD_FILE",
        "SLEEP",
        "BENCHMARK",
        "GET_LOCK",
        "RELEASE_LOCK",
        "SYS_EXEC",
        "SYS_EVAL",
        "INTO_OUTFILE",
        "INTO_DUMPFILE",
    }
)

_MAX_SQL_LENGTH = 4000


def validate_identifier(name: str) -> str:
    """
    校验并清洗数据库标识符(表名/列名)。

    :param name: 原始标识符,可带反引号
    :return: 清洗后的标识符
    :raises ValueError: 标识符非法时抛出
    """
    cleaned = str(name).strip().strip("`").strip()
    if not _IDENTIFIER_RE.match(cleaned):
        raise ValueError(f"非法标识符: {name!r},仅允许字母、数字、下划线")
    return cleaned


def assert_readonly_sql(query: str) -> str:
    """
    基于 sqlglot AST 校验 SQL 语句为单条只读查询。

    :param query: 待执行的 SQL
    :return: 清洗后的 SQL(去除行尾分号)
    :raises ValueError: 非只读、多语句、语法非法或超长时抛出
    """
    sql = (query or "").strip()
    if not sql:
        raise ValueError("SQL 语句不能为空")
    if len(sql) > _MAX_SQL_LENGTH:
        raise ValueError(f"SQL 语句过长(>{_MAX_SQL_LENGTH} 字符),已拒绝执行")

    cleaned = sql.rstrip(";").strip()
    if not cleaned:
        raise ValueError("SQL 语句不能为空")

    try:
        statements = [stmt for stmt in parse(cleaned, read="mysql") if stmt is not None]
    except ParseError as exc:
        raise ValueError(f"已拦截无法解析或包含非法子句的 SQL: {exc}") from exc

    if len(statements) != 1:
        raise ValueError("仅允许执行单条只读 SQL，已拦截多语句输入")

    tree = statements[0]
    if not isinstance(tree, _ALLOWED_ROOT_TYPES):
        raise ValueError(f"仅允许只读查询(SELECT/SHOW/DESCRIBE/EXPLAIN)，已拦截语句类型: {type(tree).__name__}")

    for node in tree.walk():
        if isinstance(node, _FORBIDDEN_NODE_TYPES):
            raise ValueError(f"已拦截非只读或高危 SQL 节点: {type(node).__name__}")
        if isinstance(node, exp.Anonymous):
            func_name = (node.name or "").upper()
            if func_name in _FORBIDDEN_FUNCTIONS:
                raise ValueError(f"已拦截高危函数调用: {func_name}")
        elif isinstance(node, exp.Func):
            func_name = (node.sql_name() or "").upper()
            if func_name in _FORBIDDEN_FUNCTIONS:
                raise ValueError(f"已拦截高危函数调用: {func_name}")

    return cleaned


def safe_identifier_or_error(name: str) -> str:
    """
    兼容旧调用风格的校验:非法时返回错误信息字符串而非抛异常。
    供 db_tools 直接拼进返回结果使用。
    """
    try:
        return validate_identifier(name)
    except ValueError as e:
        return f"错误: {e}"
