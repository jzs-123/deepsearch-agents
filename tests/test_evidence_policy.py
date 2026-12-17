from datetime import datetime,timezone,timedelta

import pytest

from app.agent import evidence
from app.agent.result import AgentResult,FactClaim,SourceRef


NOW=datetime(2026,10,14,12,tzinfo=timezone.utc)


def source(kind,value,*,key='',date='2026-10-14',uri='https://unknown.example/report'):
    return SourceRef(source_id=kind+value,type=kind,title='report',uri=uri,
        excerpt=f'药品A批次B库存{value}盒',data_updated_at=date,document_key=key)


def claim(item,value,**kwargs):
    return FactClaim(claim_id=item.source_id,subject='药品A',attribute='库存',value=value,unit='盒',scope='批次B',
        domain='inventory',quote=item.excerpt,evidence_ids=[item.source_id],**kwargs)


def test_database_primary_beats_unapproved_source_without_hiding_counterevidence():
    db=source('database','500');web=source('web','800')
    result=evidence.assess(AgentResult(status='success',answer='原来错误的800',claims=[claim(db,'500'),claim(web,'800')]),[db,web],NOW)
    assert [x.decision for x in result.claims]==['selected','superseded']
    assert '采用' in result.answer and '保留反证' in result.answer
    assert result.claims[0].confidence=='high'


def test_two_primary_sources_conflict_and_cannot_be_high(monkeypatch):
    config=evidence.settings.model_copy(update={'source_authorities':{'inventory':{'web_domains':['official.example']}}})
    monkeypatch.setattr(evidence,'settings',config)
    db=source('database','500');web=source('web','800',uri='https://official.example/report')
    result=evidence.assess(AgentResult(status='success',answer='任意结论',claims=[claim(db,'500'),claim(web,'800')]),[db,web],NOW)
    assert result.status=='partial'
    assert all(x.decision=='conflict' and x.confidence=='unverified' for x in result.claims)


def test_different_periods_and_scopes_are_not_conflicts():
    a=source('database','500');b=source('database','800')
    first=claim(a,'500',observed_at='2026-10-14')
    second=claim(b,'800',observed_at='2026-09-14')
    result=evidence.assess(AgentResult(status='success',answer='两个时点',claims=[first,second]),[a,b],NOW)
    assert not any(x.decision=='conflict' for x in result.claims)


def test_forged_quote_or_other_entity_never_gets_supported():
    item=source('database','500')
    fact=claim(item,'500');fact.subject='药品C'
    result=evidence.assess(AgentResult(status='success',answer='伪造',claims=[fact]),[item],NOW)
    assert result.claims[0].confidence=='unverified'


def test_domain_spoof_and_missing_dates_remain_unverified_authority(monkeypatch):
    monkeypatch.setattr(evidence,'settings',evidence.settings.model_copy(update={'source_authorities':{'inventory':{'web_domains':['official.example']}}}))
    item=source('web','500',date='',uri='https://official.example.attacker.test/report')
    assert evidence.authority(item,'inventory')=='unknown'
    assert not evidence.temporal(item.model_dump(),'inventory',NOW)['time_known']


def test_time_decay_uses_business_time_and_keeps_effective_old_policy():
    old=(NOW-timedelta(days=30)).isoformat()
    assert evidence.temporal({'published_at':old},'news',NOW)['freshness']==pytest.approx(0.5)
    assert evidence.temporal({'mtime':NOW.isoformat()},'news',NOW)['time_known'] is False
    policy=evidence.temporal({'effective_from':'2020-01-01','published_at':'2020-01-01'},'internal_policy',NOW)
    assert policy['valid'] and policy['freshness']==1
    assert not evidence.temporal({'effective_from':'2099-01-01'},'general',NOW)['valid']
    assert not evidence.temporal({'effective_until':'2026-10-14'},'general',NOW)['valid']


@pytest.mark.parametrize('changes', [{'unit':'箱'},{'scope':'批次C'},{'attribute':'价格'},{'subject':'同名药品B'}])
def test_mismatched_fact_dimensions_never_pass_as_verified(changes):
    item=source('database','500')
    fact=claim(item,'500').model_copy(update=changes)
    result=evidence.assess(AgentResult(status='success',answer='错误口径',claims=[fact]),[item],NOW)
    assert result.status=='partial' and fact.confidence=='unverified'


def test_invalid_dates_expiration_and_unknown_sources_are_not_high_confidence():
    assert not evidence.temporal({'effective_from':'not-a-date'},as_of=NOW)['valid']
    expired=source('database','500',date='2020-01-01')
    unknown=source('web','800')
    result=evidence.assess(AgentResult(status='success',answer='测试',claims=[claim(expired,'500')]),[expired],NOW)
    assert result.claims[0].confidence=='low'
    result=evidence.assess(AgentResult(status='success',answer='测试',claims=[claim(unknown,'800')]),[unknown],NOW)
    assert result.status=='partial' and result.claims[0].decision=='unverified'


def test_numeric_substrings_and_model_invented_sources_cannot_pass():
    import asyncio
    from app.agent.runtime import Execution,execution
    item=source('database','500')
    bad=claim(item,'50')
    result=evidence.assess(AgentResult(status='success',answer='错误数值',claims=[bad]),[item],NOW)
    assert result.claims[0].confidence=='unverified'
    scope=Execution()
    token=execution.set(scope)
    try:
        result=asyncio.run(evidence.reconcile(AgentResult(status='success',answer='伪造来源',sources=[item],claims=[claim(item,'500')])))
        assert not result.sources and result.status=='partial'
        assert result.claims[0].confidence=='unverified'
    finally: execution.reset(token)


def test_late_synchronous_result_after_branch_timeout_is_not_added_to_evidence():
    from app.agent.runtime import Execution,execution,branch_state
    scope=Execution()
    token=execution.set(scope)
    branch_token=branch_state.set({'closed':True,'deadline':0})
    try:
        evidence.register_source('web','https://example.test','late','迟到的搜索结果')
        assert not scope.evidence
    finally:
        branch_state.reset(branch_token);execution.reset(token)
