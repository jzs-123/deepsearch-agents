"""离线核验来源规则，不调用模型；规则用例通过率不是事实正确概率。"""

import argparse
import json
from pathlib import Path

from app.agent.evidence import assess,parsed_time
from app.agent.result import AgentResult,SourceRef


def evaluate(dataset):
    metrics={name:0 for name in ('correct_accept','false_accept','false_reject','missed_conflict','false_conflict','decision_matches','claims')}
    details=[]
    for case in dataset['cases']:
        result=AgentResult.model_validate(case['result'])
        sources=[SourceRef.model_validate(source) for source in case['sources']]
        assess(result,sources,parsed_time(dataset.get('as_of')))
        actual={claim.claim_id:claim.decision for claim in result.claims}
        if len(actual)!=len(result.claims) or set(actual)!=set(case['expected']):
            raise ValueError('每条 claim 必须有且只有一个预期标签：'+case['id'])
        for key,expected in case['expected'].items():
            if expected not in ('supported','selected','superseded','conflict','unverified'):
                raise ValueError('未知预期标签：'+expected)
            observed=actual[key]
            accepted=observed in ('supported','selected')
            wanted=expected in ('supported','selected')
            metrics['claims']+=1
            metrics['correct_accept']+=int(accepted and wanted)
            metrics['false_accept']+=int(accepted and not wanted)
            metrics['false_reject']+=int(wanted and not accepted)
            metrics['missed_conflict']+=int(expected=='conflict' and observed!='conflict')
            metrics['false_conflict']+=int(expected!='conflict' and observed=='conflict')
            metrics['decision_matches']+=int(observed==expected)
        details.append({'case_id':case['id'],'actual':actual,'expected':case['expected'],'status':result.status,
                        'confidence':{claim.claim_id:claim.confidence for claim in result.claims},
                        'reasons':{claim.claim_id:claim.reasons for claim in result.claims}})
    accepted=metrics['correct_accept']+metrics['false_accept']
    return {'mode':'offline_evidence_rules','dataset_kind':dataset.get('kind','unverified_labels'),
            'is_ragas':False,'is_probability_calibration':False,'scenarios':len(details),'metrics':metrics,
            'rates':{'acceptance_coverage':accepted/metrics['claims'] if metrics['claims'] else None,
                     'error_among_accepted':metrics['false_accept']/accepted if accepted else None},'details':details}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    report=evaluate(json.loads(Path(args.dataset).read_text(encoding='utf-8')))
    Path(args.output).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report['metrics'],ensure_ascii=False))


if __name__=='__main__':
    main()
