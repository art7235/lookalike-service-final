from fastapi import FastAPI
from app.api.routes import router
from app.core.state import state
from app.ml.model import load_model
from app.monitoring.validation import validate_data

app = FastAPI()
app.include_router(router)

@app.get("/ready")
def ready():
    return {"status": "ok"}

@app.on_event("startup")
async def startup():
    import os
    from app.api.routes import load_all_tables

    model, user_features = load_model()
    if model is not None:
        state.model = model
        state.last_features = user_features
        state.model_version = "1.0"
        state.trained_on = "v11"
        state.ready = True
        print("Model loaded from disk!")

    if os.path.exists("data/processed/v11"):
        tables = load_all_tables("v11")
        if tables:
            state.current_tables = tables
            state.data_version = "v11"
            print(f"Tables loaded: {list(tables.keys())}")
                
            validation_result = validate_data(tables, "v11")
            state.last_validation = validation_result
            print(f"Validation at startup: valid={validation_result['valid']}, checks={validation_result['checks_total']}")