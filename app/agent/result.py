"""主 Agent 最终结果契约与有限的 Schema 纠错预算。"""

from contextvars import ContextVar
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


class SourceRef(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source_id: str
    type: Literal["web", "database", "upload", "rag"]
    title: str
    uri: str = ""
    locator: str = ""
    excerpt: str = ""
    publisher: str = ""
    observed_at: str = ""
    published_at: str = ""
    data_updated_at: str = ""
    effective_from: str = ""
    effective_until: str = ""
    revision_id: str = ""
    document_key: str = ""
    content_hash: str = ""
    approval_key: str = ""
    namespace: str = ""
    authority: Literal["primary", "unknown"] = "unknown"


class FactClaim(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    claim_id: str
    domain: Literal["inventory", "internal_policy", "public_policy", "news", "general"] = "general"
    subject: str
    attribute: str
    value: str
    unit: str = ""
    scope: str = ""
    observed_at: str = ""
    evidence_ids: list[str]
    quote: str = ""
    confidence: Literal["high", "medium", "low", "unverified"] = "unverified"
    decision: Literal["supported", "selected", "conflict", "superseded", "unverified"] = "unverified"
    reasons: list[str] = Field(default_factory=list)

    @field_validator('claim_id','subject','attribute','value')
    @classmethod
    def nonempty_fact(cls,value):
        if not value.strip(): raise ValueError('事实标识、主体、属性和值不能为空')
        return value


class ClaimsOutput(BaseModel):
    claims: list[FactClaim]


class ArtifactRef(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    path: str
    title: str = ""


class AgentResult(BaseModel):
    """通过此工具提交最终答案；sources 放引用来源，artifacts 仅放当前会话新生成的交付文件（禁止填知识库源文档）。"""
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal["2.0", "3.0"] = "3.0"
    status: Literal["success", "partial", "refused", "failed"]
    answer: str = Field(min_length=1)
    sources: list[SourceRef] = Field(default_factory=list)
    artifacts: list[ArtifactRef] = Field(
        default_factory=list,
        description="仅填写当前会话工作目录中实际新生成的交付文件（CSV/Markdown/PDF）；严禁填入知识库原始参考文档名或网页地址。",
    )
    warnings: list[str] = Field(default_factory=list)
    claims: list[FactClaim] = Field(default_factory=list)

    @field_validator("answer")
    @classmethod
    def nonempty_answer(cls, value):
        if not value.strip():
            raise ValueError("answer 不能为空")
        return value


class StructuredResultError(ValueError):
    pass


structure_retry_budget: ContextVar[list[int] | None] = ContextVar("structure_retry_budget", default=None)


def retry_structure(error: Exception) -> str:
    budget = structure_retry_budget.get()
    if not budget or budget[0] <= 0:
        raise StructuredResultError("Agent 最终结果未通过 Schema 校验") from error
    budget[0] -= 1
    return f"最终结果格式无效：{error}。请调用 AgentResult 工具提交符合 Schema 的完整结果，不要用 Markdown 代码块或自由文本替代。"
