"""Independent, synthetic-data implementation. Not the original faculty scorer."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

SIGNALS = ['after_hours', 'download_mb', 'sensitive_access', 'external_mb', 'failed_logins', 'privilege_changes']
WEIGHTS = np.array([.30, .35, .30, .50, .20, .35])


def generate(seed=42):
    rng = np.random.default_rng(seed)
    rows, people, labels = [], [], []
    for i in range(60):
        uid = f'E{i:03d}'
        dept = ['Engineering', 'Finance', 'HR', 'Sales', 'IT Ops', 'Support'][i // 10]
        people.append((uid, dept))
        labels.append((uid, 'simulated_attack' if i < 5 else 'approved_activity' if i < 10 else 'normal'))
        rates = rng.uniform(.6, 1.4, 6) * [1, 20, 4, 1, .7, .2]
        for day, date in enumerate(pd.date_range('2026-07-01', periods=92)):
            values = rng.poisson(rates).astype(float)
            ticket = False
            if day >= 62 and day % 5 == 0:
                if i < 5:
                    values[i] += [12, 200, 30, 100, 20][i]
                    values[3] += 50
                elif i < 10:
                    values[0] += 12
                    values[1] += 150
                    ticket = True
            if day >= 62 and day % 7 == 0 and dept == 'Finance':
                values[1] += 150
            rows.append((uid, dept, date, ticket, *values))
    return (pd.DataFrame(rows, columns=['user_id', 'department', 'date', 'ticket'] + SIGNALS),
            pd.DataFrame(people, columns=['user_id', 'department']),
            pd.DataFrame(labels, columns=['user_id', 'scenario']))


def score(data):
    data = data.copy()
    data['date'] = pd.to_datetime(data['date'])
    baseline = data[data.date < '2026-09-01']
    current = data[data.date >= '2026-09-01'].copy().reset_index(drop=True)
    med = baseline.groupby('user_id')[SIGNALS].median()
    deviations = baseline[SIGNALS] - med.reindex(baseline.user_id).to_numpy()
    mad = deviations.abs().groupby(baseline.user_id).median().clip(lower=1) * 1.4826
    z = (current[SIGNALS].to_numpy() - med.reindex(current.user_id).to_numpy()) / mad.reindex(current.user_id).to_numpy()
    signal = np.clip((z - 2) / 6, 0, 1)
    raw = 100 * (1 - np.prod(1 - signal * WEIGHTS, axis=1))
    peer = pd.DataFrame(signal > .5, columns=SIGNALS).groupby([current.department, current.date]).transform('mean').to_numpy()
    adjusted = signal * np.where(current.ticket.to_numpy()[:, None], .3, 1) * (1 - .6 * peer)
    components = adjusted * WEIGHTS
    current['risk'] = 100 * (1 - np.prod(1 - components, axis=1))
    current['behaviour_risk'] = raw
    current['reasons'] = [', '.join(s for s, v in zip(SIGNALS, row) if v > .05) or 'No major deviation' for row in components]
    model = IsolationForest(n_estimators=100, random_state=42)
    model.fit(np.log1p(baseline[SIGNALS]))
    current['anomaly_score'] = -model.score_samples(np.log1p(current[SIGNALS]))
    return current


def summarize(daily):
    def aggregate(series):
        top = series.nlargest(3)
        return .6 * top.iloc[0] + .4 * top.mean()
    users = daily.groupby(['user_id', 'department']).agg(risk=('risk', aggregate), behaviour_risk=('behaviour_risk', aggregate), anomaly_score=('anomaly_score', 'max')).reset_index()
    users['level'] = np.select([users.risk >= 55, users.risk >= 30], ['High', 'Medium'], default='Low')
    return users.sort_values('risk', ascending=False).reset_index(drop=True)


def run(seed=42, directory='outputs'):
    data, people, labels = generate(seed)
    daily = score(data)
    users = summarize(daily)
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in [('synthetic_daily_activity', data), ('employees', people), ('labels', labels), ('daily_risk_scores', daily), ('user_risk_scores', users)]:
        frame.to_csv(out / (name + '.csv'), index=False)
    return daily, users, labels


if __name__ == '__main__':
    daily, users, labels = run()
    print(f'{len(daily)} review records, {len(users)} employees')
    print(users.head(10).to_string(index=False))
