import requests

base = 'http://127.0.0.1'
ver = 'v11'

tables = ['offer', 'merchant', 'people', 'transaction', 'offer_activation', 
          'offer_reward', 'financial_account', 'segments']

for table in tables:
    r = requests.post(f'{base}/data/batch', json={
        'version': ver, 'table': table,
        'batch_id': 0, 'total_batches': 1, 'records': []
    }, timeout=30)
    print(f'{table}: {r.status_code}')

r = requests.post(f'{base}/data/commit', json={'version': ver}, timeout=30)
print('commit:', r.json())