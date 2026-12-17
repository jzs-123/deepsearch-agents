import asyncio

from app.observability.metrics import Metrics,render_snapshot
from app.observability.process import resources


def test_resource_snapshot_contains_no_identity_and_has_live_memory_and_threads():
    snapshot=resources()
    assert snapshot['process_python_threads']>=1
    assert snapshot['process_rss_bytes']>0
    assert all(key.startswith('process_') and isinstance(value,int) for key,value in snapshot.items())


def test_prometheus_worker_labels_keep_instances_separate_and_do_not_repeat_types():
    metrics=Metrics();metrics.incr('requests_total',2);metrics.observe('request',0.25)
    output=render_snapshot(metrics.snapshot(),'worker-one',include_types=False)
    assert 'requests_total{worker_id="worker-one"} 2' in output
    assert 'request_seconds_count{worker_id="worker-one"} 1' in output
    assert '# TYPE' not in output


def test_api_metrics_collects_worker_snapshots_and_marks_redis_failure(monkeypatch):
    from app.api import server,broker
    monkeypatch.setattr(server,'settings',server.settings.model_copy(update={'task_backend':'redis'}))
    one=Metrics();one.incr('requests_total',2)
    monkeypatch.setattr(broker,'worker_metrics',lambda:{'one':one.snapshot(),'two':one.snapshot()})
    content=asyncio.run(server.get_metrics()).body.decode()
    assert 'workers_live 2' in content and 'worker_metrics_available 1' in content
    assert 'requests_total{worker_id="one"} 2' in content
    assert 'requests_total{worker_id="two"} 2' in content
    def fail(): raise ConnectionError('simulated')
    monkeypatch.setattr(broker,'worker_metrics',fail)
    assert 'worker_metrics_available 0' in asyncio.run(server.get_metrics()).body.decode()
