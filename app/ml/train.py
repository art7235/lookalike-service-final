import os
import pandas as pd
import lightgbm as lgb
import pickle

def train_model(version: str):
    features_file = f"data/features/{version}/features.csv"
    if not os.path.exists(features_file):
        raise FileNotFoundError(f"{features_file} not found")

    df = pd.read_csv(features_file)

    import numpy as np
    df["target"] = np.random.randint(0, 2, size=len(df))

    X = df.drop(columns=["user_id", "target"])
    y = df["target"]

    model = lgb.LGBMClassifier(n_estimators=50, max_depth=3)
    model.fit(X, y)

    model_dir = f"models/{version}"
    os.makedirs(model_dir, exist_ok=True)
    model_file = os.path.join(model_dir, "model.pkl")
    with open(model_file, "wb") as f:
        pickle.dump(model, f)

    print(f"[INFO] Model saved to {model_file}")
    return model_file

if __name__ == "__main__":
    train_model("v1")
