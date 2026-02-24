from collections import defaultdict
import pandas as pd

class ServiceState:
    def __init__(self):
        self.ready = True
        self.model_version = None
        self.data_version = None
        self.pipeline_status = "idle"
        self.trained_on = None

        self.received_batch_keys = set()
        self.received_batches = defaultdict(lambda: defaultdict(set))
        self.buffer = defaultdict(lambda: defaultdict(list))
        self.committed_versions = set()

        self.model = None
        self.last_features = None
        self.current_tables = {}

        self.last_drift = {
            "drift_detected": False,
            "drift_score": 0.0,
            "action_taken": "none"
        }
        self.last_validation = {
            "version": "none",
            "valid": False,
            "checks_total": 0,
            "checks_passed": 0,
            "checks_failed": 0,
            "failed_checks": []
        }

        self.experiments = []

state = ServiceState()