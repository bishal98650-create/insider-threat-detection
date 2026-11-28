import json
from pathlib import Path
from sklearn.metrics import roc_auc_score
from core import run


def evaluate():
    daily, users, labels = run()
    joined = users.merge(labels, on='user_id', validate='one_to_one')
    truth = joined.scenario.eq('simulated_attack')
    result = {'synthetic_only': True, 'employees': len(joined), 'review_rows': len(daily), 'simulated_attacks': int(truth.sum()), 'auc': {c: float(roc_auc_score(truth, joined[c])) for c in ['risk', 'behaviour_risk', 'anomaly_score']}}
    Path('outputs/evaluation.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    print(json.dumps(evaluate(), indent=2))
