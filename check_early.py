"""Compare the paired update-500 test scores against the raw histories."""
import csv
import json
from pathlib import Path

labels = {'K6': '2D', 'K1': '2C', 'K0': 'D+C', 'S': 'Solo'}
scores = {}
for path in Path('records_early').rglob('result.json'):
    record = json.loads(path.read_text())
    job = record['identity']['job']
    row = scores.setdefault(str(job['seed']), {})
    arm = labels[job['arm']]
    if arm in row:
        raise ValueError(f'Duplicate run in {path}')
    sample, = [h['test'] for h in record['history'] if h['step'] == 500]
    row[arm] = 100 * sample['target'] / sample['n']

with open('analysis_early/endpoint500.csv', newline='') as f:
    rows = list(csv.DictReader(f))
if len(rows) != 10 or len(scores) != 10:
    raise ValueError('Expected ten paired seeds')
for expected in rows:
    seed = expected['']
    actual = scores.pop(seed)
    actual['2D-2C'] = actual['2D'] - actual['2C']
    for field in [*labels.values(), '2D-2C']:
        if round(actual[field], 4) != float(expected[field]):
            raise ValueError(f'{seed} {field} does not match the archived CSV')
print('Verified 40 update-500 scores and 10 paired differences.')
