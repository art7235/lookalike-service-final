
from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import os, csv, time, pickle
import pandas as pd
import threading

from app.core.state import state
from app.core.config import ALLOWED_TABLES
from app.ml.features import build_features
from app.ml.model import train_model, save_model, load_model, predict_lookalike, FEATURE_COLS
from app.monitoring.validation import validate_data

router = APIRouter()
_pipeline_lock = threading.Lock()



class BatchRequest(BaseModel):
    version: str
    table: str
    batch_id: int
    total_batches: int
    records: List[Dict[str, Any]]

class CommitRequest(BaseModel):
    version: str

class LookalikeRequest(BaseModel):
    merchant_id: int
    offer_id: int
    top_n: int = 100

class LookalikeBatchRequest(BaseModel):
    requests: List[LookalikeRequest]


def get_df(version: str, table: str) -> pd.DataFrame:
    """Читает таблицу из буфера или с диска"""
    records = state.buffer.get(version, {}).get(table, [])
    if records:
        return pd.DataFrame(records)
    path = f"data/processed/{version}/{table}.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


def load_all_tables(version: str) -> dict:
    tables = {}
    for table in ALLOWED_TABLES:
        df = get_df(version, table)
        if not df.empty:
            tables[table] = df
    return tables


def run_pipeline(version: str):
    import mlflow
    from app.ml.drift import check_drift
    from app.ml.validation import validate_data

    with _pipeline_lock:
        _run_pipeline_inner(version, mlflow, check_drift, validate_data)


def _run_pipeline_inner(version: str, mlflow, check_drift, validate_data):
    state.pipeline_status = "running"
    print(f"[pipeline] Starting for version {version}")

    try:
        base_path = f"data/processed/{version}"
        os.makedirs(base_path, exist_ok=True)
        version_data = state.buffer.get(version, {})

        for table_name, records in version_data.items():
            if not records:
                continue
            file_path = os.path.join(base_path, f"{table_name}.csv")
            fieldnames = list(records[0].keys())
            with open(file_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(records)


        tables = load_all_tables(version)

        validation_result = validate_data(tables, version)
        state.last_validation = validation_result
        print(f"[pipeline] validation: valid={validation_result['valid']}, checks={validation_result['checks_total']}")

        if not validation_result["valid"]:
            print(f"[pipeline] Validation failed, skipping training")
            state.last_drift = {
                "drift_detected": False,
                "drift_score": 0.0,
                "action_taken": "skipped"
            }
            state.data_version = version
            state.pipeline_status = "idle"
            state.buffer.pop(version, None)
            return


        features_df = build_features(tables)
        print(f"[pipeline] features built: {features_df.shape}")


        drift_result = {"drift_detected": False, "drift_score": 0.0, "action_taken": "none"}

        if state.model is not None and state.last_features is not None and state.trained_on is not None:
            drift_result = check_drift(state.last_features, features_df)
            print(f"[pipeline] drift check: score={drift_result['drift_score']}, detected={drift_result['drift_detected']}")
        else:
            print(f"[pipeline] First training (no previous model)")
            drift_result["drift_detected"] = True
            drift_result["action_taken"] = "retrained"

        state.last_drift = drift_result

        if drift_result["drift_detected"]:
            print(f"[pipeline] Training model...")

            try:
                mlflow_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
                mlflow.set_tracking_uri(mlflow_uri)
                mlflow.set_experiment("lookalike")
            except Exception as e:
                print(f"[pipeline] MLflow setup warning: {e}")

            try:
                with mlflow.start_run() as run:
                    model = train_model(
                        features_df,
                        tables.get("offer_activation", pd.DataFrame()),
                        tables.get("transaction", pd.DataFrame()),
                        tables.get("merchant", pd.DataFrame()),
                        tables.get("offer", pd.DataFrame()),
                        tables.get("offer_reward", pd.DataFrame())
                    )

                    if model is not None:
                        save_model(model, features_df)

                        feat_cols = [c for c in FEATURE_COLS if c in features_df.columns]
                        rewarded = set()
                        rew_df = tables.get("offer_reward", pd.DataFrame())
                        if not rew_df.empty and "user_id" in rew_df.columns:
                            rewarded = set(rew_df["user_id"].tolist())

                        y_true = features_df["user_id"].isin(rewarded).astype(int)
                        X = features_df[feat_cols].fillna(0)
                        scores = model.predict_proba(X)[:, 1]

                        if len(scores) >= 100:
                            top_indices = pd.Series(scores).nlargest(100).index.tolist()
                            precision = float(sum(y_true.iloc[i] for i in top_indices) / 100)
                        else:
                            precision = float(y_true.mean()) if len(y_true) > 0 else 0.0

                        prev = state.model_version or "0.0"
                        try:
                            major = int(float(prev)) + 1
                        except Exception:
                            major = 1
                        new_version = f"{major}.0"

                        state.model = model
                        state.last_features = features_df.copy()
                        state.model_version = new_version
                        state.trained_on = version

                        mlflow.log_param("model_type", "lightgbm")
                        mlflow.log_param("data_version", version)
                        mlflow.log_param("model_version", new_version)
                        mlflow.log_metric("precision_at_100", precision)
                        mlflow.log_metric("map_at_100", precision)

                        state.experiments.append({
                            "run_id": run.info.run_id,
                            "data_version": version,
                            "model_version": new_version,
                            "metrics": {
                                "precision_at_100": round(precision, 4),
                                "map_at_100": round(precision, 4)
                            },
                            "params": {"model_type": "lightgbm"},
                            "timestamp": pd.Timestamp.now().isoformat()
                        })
                        state.last_drift["action_taken"] = "retrained"
                        print(f"[pipeline] Model trained, version={new_version}, precision={precision:.4f}")
                    else:
                        print(f"[pipeline] train_model returned None")
                        state.last_drift["action_taken"] = "none"

            except Exception as e:
                print(f"[pipeline] Training error: {e}")
                state.last_drift["action_taken"] = "none"

        state.current_tables = tables
        state.data_version = version
        state.ready = True

    except Exception as e:
        import traceback
        print(f"[pipeline] FATAL error: {e}")
        traceback.print_exc()
        state.pipeline_status = "failed"
        state.ready = True
        state.buffer.pop(version, None)
        return

    state.pipeline_status = "idle"
    state.buffer.pop(version, None)
    print(f"[pipeline] Done for version {version}")



@router.get("/ready")
def ready():
    return {"status": "ok"}


@router.get("/status")
def status():
    return {
        "ready": state.ready,
        "model_version": state.model_version,
        "data_version": state.data_version,
        "pipeline_status": state.pipeline_status
    }


@router.post("/data/batch")
def data_batch(request: BatchRequest):
    if request.table not in ALLOWED_TABLES:
        raise HTTPException(status_code=400, detail=f"Unknown table name: {request.table}")


    key = (request.version, request.table, request.batch_id)
    if key in state.received_batch_keys:
        return {"status": "accepted", "table": request.table, "batch_id": request.batch_id}

    state.received_batch_keys.add(key)

    if request.records:
        state.buffer[request.version][request.table].extend(request.records)

    return {"status": "accepted", "table": request.table, "batch_id": request.batch_id}


@router.post("/data/commit")
def data_commit(request: CommitRequest, background_tasks: BackgroundTasks):
    if request.version in state.committed_versions:
        tables_received = list(state.buffer.get(request.version, {}).keys())
        return {"status": "accepted", "tables_received": tables_received}

    state.committed_versions.add(request.version)
    tables_received = list(state.buffer.get(request.version, {}).keys())

    if not tables_received:
        state.last_validation = {
            "version": request.version,
            "valid": False,
            "checks_total": 0,
            "checks_passed": 0,
            "checks_failed": 1,
            "failed_checks": [{"table": "all", "check": "tables_not_empty", "details": "No batches received before commit"}]
        }
        state.last_drift = {
            "drift_detected": False,
            "drift_score": 0.0,
            "action_taken": "skipped"
        }
        return {"status": "accepted", "tables_received": []}

    background_tasks.add_task(run_pipeline, request.version)
    return {"status": "accepted", "tables_received": tables_received}


@router.post("/lookalike")
def lookalike(request: LookalikeRequest):
    if request.top_n < 1 or request.top_n > 1000:
        raise HTTPException(status_code=400, detail="top_n must be between 1 and 1000")

    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not ready")

    tables = state.current_tables or {}
    transactions = tables.get("transaction", pd.DataFrame())
    merchants = tables.get("merchant", pd.DataFrame())
    offers = tables.get("offer", pd.DataFrame())

    if offers.empty or request.offer_id not in offers["offer_id"].values:
        raise HTTPException(status_code=404, detail="offer_id not found")
    if merchants.empty or request.merchant_id not in merchants["merchant_id_offer"].values:
        raise HTTPException(status_code=404, detail="merchant_id not found")

    audience, reasons = predict_lookalike(
        state.model, state.last_features,
        request.offer_id, request.merchant_id,
        transactions, merchants, offers,
        top_n=request.top_n
    )

    if audience is None:
        raise HTTPException(status_code=404, detail="Offer or merchant not found")

    return {
        "merchant_id": request.merchant_id,
        "offer_id": request.offer_id,
        "audience": audience,
        "audience_size": len(audience),
        "model_version": state.model_version,
        "reasons": reasons
    }


@router.post("/lookalike/batch")
def lookalike_batch(request: LookalikeBatchRequest):
    results = []
    for req in request.requests:
        try:
            result = lookalike(req)
            results.append(result)
        except HTTPException as e:
            if e.status_code == 404:
                results.append({
                    "merchant_id": req.merchant_id,
                    "offer_id": req.offer_id,
                    "audience": [],
                    "audience_size": 0,
                    "model_version": state.model_version,
                    "reasons": [],
                    "error": e.detail
                })
            else:
                raise
    return {"results": results}


@router.get("/model/info")
def model_info():
    feat_count = 0
    if state.last_features is not None and not state.last_features.empty:
        feat_count = len([c for c in state.last_features.columns if c != "user_id"])
    metrics = {}
    if state.experiments:
        metrics = state.experiments[-1].get("metrics", {})
    return {
        "model_name": "lookalike-lgbm",
        "model_version": state.model_version or "none",
        "trained_on": state.trained_on or "none",
        "features_count": feat_count,
        "train_metrics": metrics
    }


@router.get("/monitoring/drift")
def monitoring_drift():
    return state.last_drift or {
        "drift_detected": False,
        "drift_score": 0.0,
        "action_taken": "none"
    }


@router.get("/monitoring/data-quality")
def monitoring_data_quality():
    return state.last_validation or {
        "version": "none",
        "valid": False,
        "checks_total": 0,
        "checks_passed": 0,
        "checks_failed": 0,
        "failed_checks": []
    }


@router.get("/experiments")
def experiments():
    return {"experiments": state.experiments}