"""来源由真实工具登记；模型可抽取事实，权威等级和裁决由规则计算。"""

import asyncio
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from urllib.parse import urlparse

from app.agent.result import SourceRef, ClaimsOutput
from app.agent.runtime import execution, branch_state
from app.core.config import settings


def parsed_time(value):
    if not value:
        return None
    try:
        result = datetime.fromisoformat(str(value).replace('Z','+00:00'))
        return result.replace(tzinfo=timezone.utc) if result.tzinfo is None else result.astimezone(timezone.utc)
    except ValueError:
        return None


def temporal(metadata, domain='general', as_of=None):
    now = as_of or datetime.now(timezone.utc)
    start = parsed_time(metadata.get('effective_from'))
    end = parsed_time(metadata.get('effective_until'))
    malformed = any(metadata.get(key) and parsed_time(metadata[key]) is None for key in ('effective_from','effective_until','published_at','data_updated_at'))
    valid = not malformed and not (start and start>now or end and now>=end)
    date = parsed_time(metadata.get('data_updated_at') or metadata.get('published_at'))
    if date and date>now:
        valid=False
    if as_of is not None and start is None and date is None:
        valid=False
    half = settings.freshness_half_life_days.get(domain,0)
    freshness = 2 ** (-max(0,(now-date).total_seconds()/86400)/half) if date and half>0 else 1.0
    return {'valid':valid,'freshness':freshness,'time_known':date is not None or start is not None,
            'reason':'有效期不匹配' if not valid else ('时间未知' if date is None and start is None else '有效')}


def document_approval_key(source):
    fields=('namespace','document_key','revision_id','content_hash','effective_from','effective_until','published_at','data_updated_at')
    digest=hashlib.sha256(json.dumps({key:getattr(source,key) for key in fields},sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    return f'{source.namespace}/{source.document_key}@{source.revision_id}#{digest}'


def authority(source, domain):
    if source.type=='database' and domain=='inventory':
        return 'primary'
    rules=settings.source_authorities.get(domain,{})
    hostname=(urlparse(source.uri).hostname or '').lower()
    allowed=rules.get('web_domains',[])
    if source.type=='web' and any(hostname==domain or hostname.endswith('.'+domain) for domain in allowed):
        return 'primary'
    approved=document_approval_key(source)
    if source.type in ('rag','upload') and source.document_key and source.revision_id and source.content_hash and approved in rules.get('documents',[]):
        return 'primary'
    return 'unknown'


def register_source(kind, uri, title, excerpt, **metadata):
    from app.security.auth import get_identity_context
    identity=get_identity_context()
    source_id=kind+':'+hashlib.sha256(f'{uri}\0{metadata.get("revision_id","")}\0{metadata.get("locator","")}\0{excerpt}'.encode()).hexdigest()[:20]
    source=SourceRef(source_id=source_id,type=kind,uri=uri,title=title,excerpt=str(excerpt)[:12000],
        namespace=identity.tenant_id if identity else 'default',
        **{key:str(value or '') for key,value in metadata.items() if key in SourceRef.model_fields and key not in {'type','source_id','uri','title','excerpt','authority','namespace','approval_key'}})
    if kind in ('rag','upload') and source.content_hash:
        source.approval_key=document_approval_key(source)
    scope=execution.get()
    branch=branch_state.get()
    if scope and not scope.cancelled and not (branch and branch['closed']):
        with scope.lock:
            scope.evidence[source_id]=source
            scope.persist()
    return source


def assess(result, sources, as_of=None):
    from app.agent.fact_alignment import aligned
    registry={source.source_id:source for source in sources}
    result.sources=list(registry.values())
    groups=defaultdict(list)
    comparison_values={}
    for claim in result.claims:
        support=[registry[key] for key in claim.evidence_ids if key in registry]
        # 模型报出的等级不可信，必须重新计算；至少能在真实原文找到直接的值。
        support=[source for source in support if claim.quote and claim.quote in source.excerpt
            and claim.value in claim.quote and claim.subject in claim.quote
            and claim.attribute in claim.quote and (not claim.unit or claim.unit in claim.quote)
            and (not claim.scope or claim.scope in claim.quote)
            and temporal(source.model_dump(),claim.domain,as_of)['valid']]
        if re.fullmatch(r'[+-]?\d+(?:\.\d+)?',claim.value):
            support=[source for source in support if re.search(r'(?<![\d.])'+re.escape(claim.value)+r'(?![\d.])',claim.quote)]
        claim.confidence='unverified'; claim.decision='unverified'; claim.reasons=[]
        primary=[source for source in support if authority(source,claim.domain)=='primary'
                 and temporal(source.model_dump(),claim.domain,as_of)['freshness']>=0.5]
        if support:
            claim.decision='supported' if primary else 'unverified'
            claim.confidence='medium' if primary else 'low'
            claim.reasons.append('真实依据包含该值；'+('主来源' if primary else '来源尚未确认'))
            if primary and any(temporal(source.model_dump(),claim.domain,as_of)['time_known']
                               and temporal(source.model_dump(),claim.domain,as_of)['freshness']>=0.5 for source in primary):
                claim.confidence='high'
            if any(temporal(source.model_dump(),claim.domain,as_of)['freshness']<0.5 for source in support):
                claim.confidence='low'
                claim.reasons.append('业务资料已超过一个半衰期，需要更新依据')
            for source in support: source.authority=authority(source,claim.domain)
        else:
            claim.reasons.append('缺少可验证且有效的直接依据')
        try:
            key,comparison=aligned(claim)
        except ValueError:
            claim.decision='unverified';claim.confidence='unverified'
            claim.reasons.append('事实数值或业务时点无法规范，请明确有限数值和 ISO 日期或时间')
            key=(claim.subject,claim.attribute,claim.unit,claim.scope,claim.observed_at)
            comparison=claim.value
            primary=[];support=[]
        comparison_values[id(claim)]=comparison
        groups[key].append((claim,primary,support))
    for group in groups.values():
        supported=[entry for entry in group if entry[2]]
        if len({comparison_values[id(entry[0])] for entry in supported})<=1:
            continue
        primary_values={comparison_values[id(entry[0])] for entry in supported if entry[1]}
        if len(primary_values)==1:
            selected=next(iter(primary_values))
            for claim,primary,support in supported:
                claim.decision='selected' if comparison_values[id(claim)]==selected else 'superseded'
                claim.reasons.append('按该业务领域的有效主来源选择，反证仍保留')
                if claim.decision=='superseded': claim.confidence='low'
        else:
            for claim,primary,support in supported:
                claim.decision='conflict';claim.confidence='unverified'
                claim.reasons.append('同一口径存在互斥证据，无法自动确定')
            result.warnings.append('来源冲突尚未解决：'+supported[0][0].subject+' / '+supported[0][0].attribute)
            if result.status=='success': result.status='partial'
    units=defaultdict(list)
    for key,group in groups.items():
        units[(key[0],key[1],key[3],key[4])].extend((key[2],entry[0]) for entry in group if entry[2])
    for entries in units.values():
        if len({unit for unit,claim in entries})>1:
            for unit,claim in entries:
                claim.decision='unverified';claim.confidence='unverified'
                claim.reasons.append('单位缺少明确换算关系，暂不能对比或合并')
    if any(claim.decision=='unverified' for claim in result.claims):
        result.warnings.append('部分事实缺少可验证的有效原文，不能视为已经核实')
        if result.status=='success': result.status='partial'
    disputed = [claim for claim in result.claims if claim.decision in ('conflict','selected','superseded','unverified')]
    if disputed:
        # 核验后的口径由程序呈现，不能让原回答继续声称互斥值均为最终结论。
        lines=['跨来源核验结果：']
        for claim in result.claims:
            label={'selected':'采用','superseded':'保留反证','conflict':'待核实','supported':'有依据','unverified':'未核实'}[claim.decision]
            lines.append(f"- {claim.subject} / {claim.attribute}：{claim.value}{claim.unit}（{label}；{claim.confidence}）。依据：{', '.join(claim.evidence_ids)}")
        result.answer='\n'.join(lines)
        if result.artifacts:
            result.warnings.append('生成文件为原始工作产物，涉及争议的结论以核验清单为准')
    return result


async def _extract(sources):
    from app.agent.sql_query import _structured
    from langchain_core.messages import SystemMessage,HumanMessage
    extracted=await _structured(ClaimsOutput,[SystemMessage(content='把证据中的可核验事实分解成 ClaimsOutput。保留主体、属性、单位、统计范围、业务观察时点和原始值；只引用给定source_id，quote必须是包含主体与该值的原文连续摘录。不同时间/批次/单位不得合并。禁止把上传或检索时间当作业务观察时间，未知时留空，不自行裁决。'),
        HumanMessage(content=json.dumps([source.model_dump() for source in sources],ensure_ascii=False))])
    return extracted.claims


async def reconcile(result):
    scope=execution.get()
    if scope is None:
        return result
    sources=list(scope.evidence.values())
    if not result.claims and len({source.type for source in sources})>1:
        try:
            result.claims=await _extract(sources)
        except Exception:
            result.warnings.append('未完成跨来源事实核验，不能把相关性分数解释为正确概率')
            if result.status=='success': result.status='partial'
    result=assess(result,sources)
    from app.agent.evidence_recheck import candidate,refresh
    from app.agent.runtime import error_code
    from app.api.monitor import monitor
    from app.observability.metrics import metrics
    source=candidate(result,sources)
    with scope.lock:
        allowed=(source is not None and scope.evidence_rechecks<settings.agent_max_evidence_rechecks
                 and scope.tool_calls<settings.agent_max_tool_calls and scope.remaining()>0 and not scope.cancelled)
        if allowed:
            from app.api.task_store import assert_worker_owner
            assert_worker_owner()
            scope.evidence_rechecks+=1;scope.tool_calls+=1;scope.persist()
    if allowed:
        metrics.incr('evidence_rechecks_total')
        monitor._emit('evidence_recheck','冲突依据复核一次',{'source_id':source.source_id,'attempt':scope.evidence_rechecks})
        try:
            async with asyncio.timeout(min(30,scope.remaining())):
                fresh=await refresh(source)
                if fresh.source_id!=source.source_id:
                    claims=await _extract([fresh])
                    for claim in claims:
                        claim.claim_id='recheck-'+hashlib.sha256(claim.model_dump_json().encode()).hexdigest()[:16]
                    result.claims.extend(claims)
                result=assess(result,list(scope.evidence.values()))
        except Exception as exc:
            result.warnings.append('一次来源复核未完成：'+error_code(exc)+'；保留原始冲突，请人工核实')
        if any(claim.decision=='conflict' for claim in result.claims):
            result.warnings.append('一次来源复核后仍存在冲突，请人工核实')
    result.warnings=list(dict.fromkeys(result.warnings))
    for claim in result.claims:
        metrics.incr('evidence_decision_'+claim.decision+'_total')
    return result
