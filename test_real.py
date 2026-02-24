import requests
import pandas as pd
import time

base = 'http://127.0.0.1'
ver = f'v{int(time.time())}'
BATCH_SIZE = 500

tables = {
    'offer': 'data/raw/v1/t_offer.csv',
    'merchant': 'data/raw/v1/t_merchant.csv',
    'people': 'data/raw/v1/prod_clients.csv',
    'offer_reward': 'data/raw/v1/offer_reward.csv',
    'segments': 'data/raw/v1/prizm_segments.csv',
    'transaction': 'data/raw/v1/prod_financial_transaction.csv',
}

for table, path in tables.items():
    df = pd.read_csv(path, nrows=2000)
    df = df.fillna(0)
    total = len(df)
    total_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE
    for batch_id in range(total_batches):
        chunk = df.iloc[batch_id*BATCH_SIZE:(batch_id+1)*BATCH_SIZE]
        r = requests.post(f'{base}/data/batch', json={
            'version': ver, 'table': table,
            'batch_id': batch_id, 'total_batches': total_batches,
            'records': chunk.to_dict('records')
        }, timeout=60)
        print(f'{table} батч {batch_id+1}/{total_batches}: {r.status_code}')

r = requests.post(f'{base}/data/commit', json={'version': ver}, timeout=30)
print('commit:', r.json())

print('Waiting...')
for i in range(60):
    time.sleep(5)
    s = requests.get(f'{base}/status').json()
    print(f'  {i*5}s: {s["pipeline_status"]}, model={s["model_version"]}')
    if s['pipeline_status'] == 'idle':
        print('Done!')
        break