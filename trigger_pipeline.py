import sys
sys.path.insert(0, '/app')
import os
os.chdir('/app')

from app.core.state import state
from app.api.routes import load_all_tables
from app.ml.features import build_features
from app.ml.model import train_model, save_model
import pandas as pd

ver = 'v11'
print('Loading tables...')
tables = load_all_tables(ver)
for k, v in tables.items():
    print(f'  {k}: {len(v)} rows')

print('Building features...')
features_df = build_features(tables)
print(f'Features shape: {features_df.shape}')

print('Training model...')
model = train_model(
    features_df,
    tables.get('offer_activation', pd.DataFrame()),
    tables.get('transaction', pd.DataFrame()),
    tables.get('merchant', pd.DataFrame()),
    tables.get('offer', pd.DataFrame()),
    tables.get('offer_reward', pd.DataFrame()),
)
print(f'Model: {model}')
save_model(model, features_df)
print('Saved!')
