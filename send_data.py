import requests
import pandas as pd
import time

base = 'http://127.0.0.1'
ver = 'v10'
BATCH_SIZE = 500
TIMEOUT = 300

tables = {
    'offer': ('data/raw/v1/t_offer.csv', None),
    'merchant': ('data/raw/v1/t_merchant.csv', None),
    'people': ('data/raw/v1/prod_clients.csv', None),
    'transaction': ('data/raw/v1/prod_financial_transaction.csv', 500000),
    'offer_activation': ('data/raw/v1/offer_activation.csv', None),
    'offer_reward': ('data/raw/v1/offer_reward.csv', None),
    'financial_account': ('data/raw/v1/financial_account.csv', None),
    'segments': ('data/raw/v1/prizm_segments.csv', None),
}

for table, (path, nrows) in tables.items():
    print(f'\nЗагружаем {table}...')
    try:
        df = pd.read_csv(path, nrows=nrows)
    except FileNotFoundError:
        print(f'  ФАЙЛ НЕ НАЙДЕН: {path}, пропускаем')
        continue

    df = df.dropna(how='all')
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].fillna('')
    for col in df.select_dtypes(include='number').columns:
        df[col] = df[col].fillna(0)

    total_rows = len(df)
    total_batches = (total_rows + BATCH_SIZE - 1) // BATCH_SIZE
    print(f'  {total_rows} строк → {total_batches} батчей')

    for batch_id in range(total_batches):
        chunk = df.iloc[batch_id * BATCH_SIZE:(batch_id + 1) * BATCH_SIZE]
        records = chunk.to_dict('records')
        payload = {
            'version': ver, 'table': table,
            'batch_id': batch_id, 'total_batches': total_batches,
            'records': records
        }
        for attempt in range(5):
            try:
                r = requests.post(f'{base}/data/batch', json=payload, timeout=TIMEOUT)
                if r.status_code == 200:
                    print(f'  батч {batch_id+1}/{total_batches} ✓')
                else:
                    print(f'  ОШИБКА батч {batch_id}: {r.status_code}')
                break
            except requests.exceptions.Timeout:
                print(f'  таймаут батч {batch_id}, попытка {attempt+1}/5...')
                time.sleep(3)

r = requests.post(f'{base}/data/commit', json={'version': ver}, timeout=120)
print('\ncommit:', r.json())