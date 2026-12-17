import json
from pathlib import Path

from app.agent.eval_evidence import evaluate


def test_synthetic_rules_report_counts_incorrect_acceptance_and_conflicts():
    dataset=json.loads((Path(__file__).resolve().parents[1]/'examples/evidence-policy-cases.json').read_text(encoding='utf-8'))
    report=evaluate(dataset)
    assert report['scenarios']==19
    assert report['metrics']=={'correct_accept':10,'false_accept':0,'false_reject':0,'missed_conflict':0,
                               'false_conflict':0,'decision_matches':29,'claims':29}
    assert report['rates']['acceptance_coverage']==10/29
    assert report['rates']['error_among_accepted']==0
    assert report['is_ragas'] is False and report['is_probability_calibration'] is False
    dataset['cases'][0]['expected']['stock']='unverified'
    assert evaluate(dataset)['metrics']['false_accept']==1
