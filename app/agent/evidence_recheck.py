"""冲突时只复读一次已登记来源；不把内部事实交给公开搜索。"""

import asyncio
import json
from datetime import datetime,timezone
from urllib.parse import urlparse


def candidate(result, sources):
    from app.agent.evidence import authority
    registry={item.source_id:item for item in sources}
    for claim in result.claims:
        if claim.decision!='conflict': continue
        for key in claim.evidence_ids:
            source=registry.get(key)
            if source is None: continue
            if source.type=='database' and claim.domain=='inventory' and source.locator:
                return source
            if source.type=='rag' and source.document_key and source.uri.startswith('rag://'):
                return source
            if source.type=='web' and authority(source,claim.domain)=='primary' and source.uri.startswith('https://'):
                return source
    return None


def _read(source):
    from app.core.model_gateway import remaining
    if remaining()<=0: raise TimeoutError('复核期限已到')
    if source.type=='database':
        from app.tools.db_tools import execute_database_query
        from app.utils.sql_guard import assert_readonly_sql
        columns,rows,truncated=execute_database_query(assert_readonly_sql(source.locator))
        excerpt=json.dumps({'columns':columns,'rows':rows[:10],'row_count':len(rows),'truncated':truncated},ensure_ascii=False,default=str)
        return source.uri,excerpt,{'locator':source.locator,'observed_at':datetime.now(timezone.utc).isoformat()}
    if source.type=='rag':
        from app.tools.rag_tools import _open_pipeline_for_query
        pipeline=_open_pipeline_for_query(urlparse(source.uri).netloc)
        hits=pipeline.search(source.excerpt[:256],top_n=1,rewrite=False,filter={'document_key':source.document_key})
        if not hits: raise ValueError('原文档当前没有有效片段')
        chunk=hits[0].chunk
        metadata=chunk.metadata
        return f'rag://{pipeline.kb}/{chunk.source_path}',chunk.text,{'locator':str(chunk.chunk_index),
            **{key:metadata[key] for key in ('document_key','revision_id','content_hash','published_at','data_updated_at','effective_from','effective_until') if key in metadata}}
    from app.tools.tavily_tool import tavily_client
    from app.core.model_gateway import circuit_enter,circuit_finish
    from app.agent.runtime import error_code
    dependency='tavily:extract'
    circuit_enter(dependency)
    try:
        response=tavily_client.extract(urls=[source.uri],extract_depth='basic',timeout=min(30,remaining()))
    except Exception as exc:
        status=getattr(getattr(exc,'response',None),'status_code',0)
        transient=error_code(exc) in ('EXECUTION_TIMEOUT','DEPENDENCY_CONNECTION','UPSTREAM_RATE_LIMIT') or bool(status and status>=500)
        circuit_finish(dependency,True if transient else None)
        raise
    circuit_finish(dependency,False)
    item=next((item for item in response.get('results',[]) if item.get('url')==source.uri and item.get('raw_content')),None)
    if item is None: raise ValueError('原官方地址未返回可核验正文')
    return source.uri,item['raw_content'],{'published_at':source.published_at,'data_updated_at':source.data_updated_at}


async def refresh(source):
    from app.agent.evidence import register_source
    uri,excerpt,metadata=await asyncio.to_thread(_read,source)
    # 只在等待成功后登记，超时线程的迟到结果不能修改已交付的证据。
    return register_source(source.type,uri,source.title,excerpt,**metadata)
