import pytest

from app.rag.config import RagConfig
from app.rag.pipeline import RagPipeline,get_pipeline
from app.rag.calibration import retrieval_settings


def test_historical_time_excludes_future_versions_and_cache_uses_question_time(tmp_path,hash_embedder):
    config=RagConfig(data_dir=tmp_path,embedding_provider='hash',time_policy_enabled=True,
                     cache_enabled=True,audit_enabled=False,rerank_mode='off')
    pipeline=RagPipeline(kb='history',config=config,embedder=hash_embedder)
    path=tmp_path/'hours.md'
    path.write_text('---\neffective_from: "2026-10-01T00:00:00+08:00"\n---\n学校放学时间是17点。',encoding='utf-8')
    pipeline.ingest(path)
    assert not pipeline.search('学校放学时间',as_of='2026-09-30T15:59:59Z')
    assert pipeline.search('学校放学时间',as_of='2026-09-30T16:00:00Z')
    assert not pipeline.search('学校放学时间',as_of='2026-09-30T15:59:59Z')
    with pytest.raises(ValueError): pipeline.search('放学',as_of='yesterday')
    assert 'freshness_half_life_days' in retrieval_settings(config)


def test_cached_pipeline_observes_another_process_index_update(tmp_path):
    config=RagConfig(data_dir=tmp_path,embedding_provider='hash',audit_enabled=False)
    first=get_pipeline(kb='shared',config=config)
    other=RagPipeline(kb='shared',config=config)
    other.add_texts(['另一个进程更新的学校制度'],source='new.md')
    refreshed=get_pipeline(kb='shared',config=config)
    assert len(first.store)==0 and len(refreshed.store)==1


def test_historical_queries_do_not_use_undated_current_documents(tmp_path,hash_embedder):
    pipeline=RagPipeline(kb='undated',config=RagConfig(data_dir=tmp_path,embedding_provider='hash'),embedder=hash_embedder)
    pipeline.add_texts(['学校放学时间17点'],source='current.txt')
    assert pipeline.search('学校放学时间')
    assert not pipeline.search('学校放学时间',as_of='2020-01-01')
