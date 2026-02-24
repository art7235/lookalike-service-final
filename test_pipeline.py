import requests
import time

base = 'http://127.0.0.1'
ver = 'v12'

tables = ['offer', 'merchant', 'people', 'transaction', 
          'offer_activation', 'offer_reward', 'financial_account', 'segments']

for table in tables:
    r = requests.post(f'{base}/data/batch', json={
        'version': ver, 'table': table,
        'batch_id': 0, 'total_batches': 1, 'records': []
    }, timeout=30)
    print(f'{table}: {r.status_code}')

r = requests.post(f'{base}/data/commit', json={'version': ver}, timeout=30)
print('commit:', r.json())

print('Waiting for pipeline...')
for i in range(60):
    time.sleep(5)
    r = requests.get(f'{base}/status', timeout=10)
    status = r.json()
    print(f'  {i*5}s: pipeline_status={status["pipeline_status"]}, model_version={status["model_version"]}')
    if status['pipeline_status'] == 'idle':
        print('Done!')
        break