import pytest
from pydantic import ValidationError

from app.core.config import Settings


@pytest.mark.parametrize('values',[
    {'task_backend':'typo'}, {'llm_max_concurrent':0}, {'worker_concurrency':-1},
    {'worker_lease_seconds':0}, {'llm_retry_attempts':10}, {'agent_max_cost_usd':1},
    {'freshness_half_life_days':{'news':-1}}, {'task_backend':'redis'},
])
def test_invalid_runtime_configuration_fails_before_serving(values):
    with pytest.raises(ValidationError): Settings(_env_file=None,**values)
