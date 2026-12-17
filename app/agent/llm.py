"""
大模型初始化模块

负责从 .env 中读取模型配置，并创建项目统一复用的模型对象
后续主智能体和子智能体都从这里导入 model，避免在多个文件里重复加载环境变量
"""

from dotenv import find_dotenv, load_dotenv
from langchain.chat_models import init_chat_model

from app.core.config import settings
from app.core.model_gateway import async_client, sync_client

# find_dotenv 会从当前目录向上查找 .env，适合脚本和 Web 服务从不同入口启动的场景
# 集中配置已由 app.core.config 收敛,这里保留 load_dotenv 以兼容脚本直接运行
load_dotenv(find_dotenv())

# 重试只在统一请求边界执行，避免 SDK 与任务层重试相乘。
http_client = sync_client()
http_async_client = async_client()

# 使用 OpenAI 兼容协议接入模型；具体模型名由集中配置 Settings.llm_model 控制
model = init_chat_model(
    model=settings.llm_model,
    model_provider="openai",
    api_key=settings.openai_api_key,
    base_url=settings.openai_base_url,
    max_retries=0,
    timeout=settings.llm_request_timeout_seconds,
    http_client=http_client,
    http_async_client=http_async_client,
)
