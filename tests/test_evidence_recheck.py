import asyncio

import pytest

from app.agent import evidence,evidence_recheck
from app.agent.result import AgentResult,FactClaim,SourceRef
from app.agent.runtime import Execution,execution


def pair(values=('500','800'),units=('盒','盒'),times=('','')):
    sources=[SourceRef(source_id=str(i),type='database',title='模拟库存',locator='SELECT stock FROM inventory',
        excerpt=f'药品A库存{value}{unit}') for i,(value,unit) in enumerate(zip(values,units))]
    claims=[FactClaim(claim_id=source.source_id,domain='inventory',subject='药品A',attribute='库存',value=value,
        unit=unit,observed_at=date,evidence_ids=[source.source_id],quote=source.excerpt)
        for source,value,unit,date in zip(sources,values,units,times)]
    return sources,AgentResult(status='success',answer='模拟结论',claims=claims)


@pytest.mark.parametrize('values,units',[(('1','1,000'),('kg','g')),(('1.00','1'),('盒','盒')),(('1','10000'),('万元','元'))])
def test_equivalent_numbers_and_explicit_units_are_not_conflicts(values,units):
    sources,result=pair(values,units)
    evidence.assess(result,sources)
    assert [claim.decision for claim in result.claims]==['supported','supported']


def test_same_instant_in_different_timezones_conflicts_but_different_entities_do_not():
    sources,result=pair(times=('2026-10-14T12:00:00Z','2026-10-14T20:00:00+08:00'))
    evidence.assess(result,sources)
    assert all(claim.decision=='conflict' for claim in result.claims)
    sources,result=pair()
    result.claims[1].subject='药品AB'
    result.claims[1].quote=sources[1].excerpt=sources[1].excerpt.replace('药品A','药品AB')
    evidence.assess(result,sources)
    assert all(claim.decision=='supported' for claim in result.claims)


def test_unknown_packaging_conversion_requires_verification():
    sources,result=pair(('500','50'),('盒','箱'))
    evidence.assess(result,sources)
    assert result.status=='partial'
    assert all(claim.decision=='unverified' and '换算' in claim.reasons[-1] for claim in result.claims)


def test_numeric_comparison_does_not_round_distinct_large_values_into_agreement():
    sources,result=pair(('123456789012345678901234567891','123456789012345678901234567892'))
    evidence.assess(result,sources)
    assert all(claim.decision=='conflict' for claim in result.claims)


@pytest.mark.parametrize('value,date',[('NaN',''),('Infinity',''),('500','上月')])
def test_invalid_numeric_or_business_time_never_passes(value,date):
    sources,result=pair((value,'800'),times=(date,''))
    evidence.assess(result,sources)
    assert result.claims[0].decision=='unverified'


@pytest.mark.parametrize('fails',[False,True])
def test_conflict_gets_only_one_recheck_even_after_resume(tmp_path,monkeypatch,fails):
    sources,result=pair()
    scope=Execution(state_path=tmp_path/'execution.json',evidence={item.source_id:item for item in sources})
    calls=[]
    async def refresh(source):
        calls.append(source.locator)
        if fails: raise TimeoutError('simulated')
        return source
    monkeypatch.setattr(evidence_recheck,'refresh',refresh)
    token=execution.set(scope)
    try:
        asyncio.run(evidence.reconcile(result))
        restored=Execution(state_path=scope.state_path);restored.restore()
        execution.set(restored)
        asyncio.run(evidence.reconcile(result))
        assert calls==['SELECT stock FROM inventory']
        assert restored.evidence_rechecks==1 and restored.tool_calls==1
        assert result.status=='partial' and all(claim.decision=='conflict' for claim in result.claims)
        assert len(result.warnings)==len(set(result.warnings))
    finally: execution.reset(token)


def test_recheck_retains_old_evidence_and_adds_only_actual_refreshed_source(monkeypatch):
    sources,result=pair()
    fresh=SourceRef(source_id='new',type='database',title='复核',excerpt='药品A库存600盒')
    scope=Execution(evidence={item.source_id:item for item in sources})
    async def refresh(source):
        scope.evidence[fresh.source_id]=fresh
        return fresh
    async def extract(items):
        return [FactClaim(claim_id='new',domain='inventory',subject='药品A',attribute='库存',value='600',unit='盒',
            quote=fresh.excerpt,evidence_ids=['new'])]
    monkeypatch.setattr(evidence_recheck,'refresh',refresh);monkeypatch.setattr(evidence,'_extract',extract)
    token=execution.set(scope)
    try:
        result=asyncio.run(evidence.reconcile(result))
        assert {source.source_id for source in result.sources}=={'0','1','new'}
        assert len(result.claims)==3 and all(claim.decision=='conflict' for claim in result.claims)
    finally: execution.reset(token)


def test_no_public_search_for_unknown_or_private_upload_sources():
    sources,result=pair()
    for source in sources: source.type='upload';source.uri='private.txt'
    for claim in result.claims: claim.decision='conflict'
    assert evidence_recheck.candidate(result,sources) is None


def test_sql_refresh_validates_readonly_and_limits_preview(monkeypatch):
    from app.tools import db_tools
    calls=[]
    def query(sql):
        calls.append(sql);return ['药品','库存'],[['药品A',500]]*20,False
    monkeypatch.setattr(db_tools,'execute_database_query',query)
    import json
    source=SourceRef(source_id='db',type='database',title='模拟',locator='SELECT drug,stock FROM inventory')
    _,body,_=evidence_recheck._read(source)
    assert len(json.loads(body)['rows'])==10
    source.locator='DELETE FROM inventory'
    with pytest.raises(ValueError): evidence_recheck._read(source)
    assert len(calls)==1


def test_rag_refresh_stays_in_original_document_and_preserves_revision_metadata(monkeypatch):
    from types import SimpleNamespace
    from app.tools import rag_tools
    from app.rag.types import Chunk
    calls=[]
    chunk=Chunk('id','学校放学时间17:00','hours.md','policy/hours.md',2,
                metadata={'document_key':'hours','revision_id':'v2','content_hash':'body-hash'})
    def search(question,**kwargs): calls.append(kwargs);return [SimpleNamespace(chunk=chunk)]
    pipeline=SimpleNamespace(kb='school',search=search)
    monkeypatch.setattr(rag_tools,'_open_pipeline_for_query',lambda name:pipeline if name=='school' else None)
    source=SourceRef(source_id='rag',type='rag',title='制度',uri='rag://school/policy/hours.md',document_key='hours')
    uri,excerpt,metadata=evidence_recheck._read(source)
    assert uri==source.uri and metadata['revision_id']=='v2' and metadata['content_hash']=='body-hash'
    assert calls==[{'top_n':1,'rewrite':False,'filter':{'document_key':'hours'}}]


def test_web_refresh_extracts_only_original_url_without_a_search_query(monkeypatch):
    from types import SimpleNamespace
    from app.tools import tavily_tool
    from app.core import model_gateway
    calls=[]
    def extract(**kwargs):
        calls.append(kwargs);return {'results':[{'url':'https://official.example/policy','raw_content':'新原文'}]}
    monkeypatch.setattr(tavily_tool,'tavily_client',SimpleNamespace(extract=extract))
    monkeypatch.setattr(model_gateway,'circuit_enter',lambda key:None)
    monkeypatch.setattr(model_gateway,'circuit_finish',lambda *args:None)
    source=SourceRef(source_id='web',type='web',title='政策',uri='https://official.example/policy',published_at='2026-10-01')
    uri,excerpt,metadata=evidence_recheck._read(source)
    assert uri==source.uri and excerpt=='新原文' and metadata['published_at']=='2026-10-01'
    assert calls[0]['urls']==[source.uri] and 'query' not in calls[0]


@pytest.mark.parametrize('change',[{'agent_max_evidence_rechecks':0},{'agent_max_tool_calls':0}])
def test_disabled_or_exhausted_budget_skips_external_recheck(monkeypatch,change):
    sources,result=pair()
    scope=Execution(evidence={source.source_id:source for source in sources})
    monkeypatch.setattr(evidence,'settings',evidence.settings.model_copy(update=change))
    async def unexpected(source): pytest.fail('不应执行补查')
    monkeypatch.setattr(evidence_recheck,'refresh',unexpected)
    token=execution.set(scope)
    try:
        assert asyncio.run(evidence.reconcile(result)).status=='partial'
        assert scope.evidence_rechecks==0
    finally: execution.reset(token)
