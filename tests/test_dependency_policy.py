from types import SimpleNamespace

import pytest

from app.agent.runtime import error_code
from app.tools import tavily_tool
from app.core import model_gateway as gateway


def test_tavily_transient_retry_and_auth_failure_do_not_multiply(monkeypatch):
    from tavily.errors import TimeoutError,InvalidAPIKeyError
    failures=[TimeoutError(1),None]
    calls=[]
    def search(**kwargs):
        calls.append(kwargs)
        error=failures.pop(0)
        if error: raise error
        return {'results':[]}
    monkeypatch.setattr(tavily_tool,'tavily_client',SimpleNamespace(search=search))
    monkeypatch.setattr(gateway,'retry_delay',lambda *args:0)
    monkeypatch.setattr(gateway,'_breakers',{})
    assert tavily_tool._search('test','general',5,False)=={'results':[]}
    assert len(calls)==2
    failures[:]=[InvalidAPIKeyError('invalid')]
    with pytest.raises(InvalidAPIKeyError): tavily_tool._search('test','general',5,False)
    assert len(calls)==3 and error_code(InvalidAPIKeyError('invalid'))=='UPSTREAM_AUTH'


def test_approved_internal_source_is_pinned_to_tenant_and_revision(monkeypatch):
    from app.agent import evidence
    from app.agent.result import SourceRef
    source=SourceRef(source_id='doc',type='rag',title='hours',namespace='school-a',document_key='school-hours',revision_id='v2',content_hash='a'*64)
    monkeypatch.setattr(evidence,'settings',evidence.settings.model_copy(update={
        'source_authorities':{'internal_policy':{'documents':[evidence.document_approval_key(source)]}}}))
    assert evidence.authority(source,'internal_policy')=='primary'
    assert evidence.authority(source.model_copy(update={'revision_id':'v3'}),'internal_policy')=='unknown'
    assert evidence.authority(source.model_copy(update={'namespace':'school-b'}),'internal_policy')=='unknown'
    assert evidence.authority(source.model_copy(update={'content_hash':'b'*64}),'internal_policy')=='unknown'
    assert evidence.authority(source.model_copy(update={'effective_from':'2026-10-15'}),'internal_policy')=='unknown'
