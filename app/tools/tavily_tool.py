"""
Tavily 网络搜索工具模块

封装 internet_search 工具，供网络搜索子智能体检索互联网公开信息
工具内部会先通过 monitor 上报调用参数，再请求 Tavily API 返回结构化搜索结果
"""

import os
import time
from typing import Literal

from dotenv import load_dotenv
from langchain_core.tools import tool
from tavily import TavilyClient

from app.api.monitor import monitor
from app.core.config import settings

load_dotenv()


# TavilyClient 是实际访问搜索服务的客户端；模块级复用可避免每次工具调用重复初始化
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


# @tool 会把函数签名和 docstring 暴露给 DeepAgents，模型据此决定是否调用以及如何填参
@tool
def internet_search(
    query: str,
    topic: Literal["news", "finance", "general"] = "general",
    max_results: int = 5,
    include_raw_content: bool = False,
):
    """
    根据用户问题检索互联网公开信息

    注意：本工具只用于外部公开网页、新闻、政策等信息，不用于查询业务数据库或内部知识库
    :param query: 搜索关键词或自然语言问题
    :param topic: 搜索主题，可选 news、finance、general
    :param max_results: 返回的最大结果数
    :param include_raw_content: 是否返回网页原文内容；False 返回摘要，True 尝试返回更完整正文
    :return: Tavily 返回的结构化搜索结果
    """
    # 工具内部埋点比外层 stream 解析更直接：只要工具被调用，前端就能看到本次搜索参数
    # 这里只上报查询参数，不上报搜索结果正文，避免监控事件体过大
    monitor.report_tool(
        tool_name="网络搜索工具",
        args={
            "query": query,
            "topic": topic,
            "max_results": max_results,
            "include_raw_content": include_raw_content,
        },
    )

    # Tavily 返回 query、results、title、url、content 等结构化字段，后续由子智能体阅读并汇总
    result = _search(query,topic,max_results,include_raw_content)
    from app.agent.evidence import register_source
    for item in result.get("results", []):
        source = register_source("web",item.get("url",""),item.get("title",""),item.get("content",""),
            published_at=item.get("published_date",""))
        item["source_id"] = source.source_id
    return result


def _search(query,topic,max_results,include_raw_content):
    from app.agent.runtime import error_code, execution
    from app.core.model_gateway import circuit_enter,circuit_finish,remaining,retry_delay
    dependency='tavily:search'
    for attempt in range(settings.llm_retry_attempts+1):
        if remaining()<=0:
            raise TimeoutError('任务期限已到')
        circuit_enter(dependency)
        try:
            result=tavily_client.search(query=query,topic=topic,max_results=max_results,
                include_raw_content=include_raw_content,
                timeout=min(60,settings.subagent_timeout_seconds,remaining()))
        except Exception as exc:
            transient=error_code(exc) in ('EXECUTION_TIMEOUT','DEPENDENCY_CONNECTION','UPSTREAM_RATE_LIMIT')
            status=getattr(getattr(exc,'response',None),'status_code',0)
            transient=transient or bool(status and status>=500)
            circuit_finish(dependency,True if transient else None)
            if not transient or attempt>=settings.llm_retry_attempts:
                raise
            scope=execution.get()
            if scope:
                with scope.lock:
                    scope.tool_calls+=1
                if scope.tool_calls>settings.agent_max_tool_calls:
                    raise
            time.sleep(retry_delay(getattr(exc,'response',None),attempt))
        else:
            circuit_finish(dependency,False)
            return result


if __name__ == "__main__":
    from pprint import pprint

    # 本地调试入口：直接运行本文件可验证 TAVILY_API_KEY 和 Tavily API 是否可用
    pprint(
        internet_search.invoke(
            {"query": "2026中国法定节假日放假安排表，我天天都想要放假"}
        )
    )
