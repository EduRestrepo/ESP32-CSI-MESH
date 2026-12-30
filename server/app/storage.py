import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

DATA_DIR = Path(os.environ.get("DATA_DIR", "/app/data"))
FLOORPLAN_FILE = DATA_DIR / "floorplan.json"
BASELINE_FILE = DATA_DIR / "baseline.json"
TRAFFIC_FILE = DATA_DIR / "traffic_24h.json"
ML_DATASET_FILE = DATA_DIR / "ml_dataset.jsonl"
ML_MODEL_FILE = DATA_DIR / "ml_model.pkl"

DEFAULT_CONFIG: Dict[str, Any] = {
    "room": {
        "width_m": 10.0,
        "height_m": 7.5,
        "name": "My Home",
    },
    "nodes": {
        "0": {"id": 0, "name": "Wi-Fi Router", "chip": "AP", "x": 1.2, "y": 1.2},
        "1": {"id": 1, "name": "Master ESP32-S3", "chip": "ESP32-S3", "x": 2.0, "y": 6.0},
        "2": {"id": 2, "name": "Node 2 ESP32-S3", "chip": "ESP32-S3", "x": 8.2, "y": 5.8},
        "3": {"id": 3, "name": "Node 3 ESP32-C3", "chip": "ESP32-C3", "x": 7.8, "y": 1.6},
    },
    "walls": [
        {"x1": 0.3, "y1": 0.3, "x2": 9.7, "y2": 0.3, "material": "exterior"},
        {"x1": 9.7, "y1": 0.3, "x2": 9.7, "y2": 7.2, "material": "exterior"},
        {"x1": 9.7, "y1": 7.2, "x2": 0.3, "y2": 7.2, "material": "exterior"},
        {"x1": 0.3, "y1": 7.2, "x2": 0.3, "y2": 0.3, "material": "exterior"},
    ],
    "zones": [
        {"name": "Zona 1", "x1": 0.3, "y1": 0.3, "x2": 5.0, "y2": 3.75},
        {"name": "Zona 2", "x1": 5.0, "y1": 0.3, "x2": 9.7, "y2": 3.75},
        {"name": "Zona 3", "x1": 0.3, "y1": 3.75, "x2": 5.0, "y2": 7.2},
        {"name": "Zona 4", "x1": 5.0, "y1": 3.75, "x2": 9.7, "y2": 7.2},
    ],
    "attenuation_points": [],
    "known_ble": {},
    "settings": {
        "motion_threshold": 2.1,
        "breath_threshold": 0.40,
        "ble_tx_ref": -58.0,
        "ble_path_n": 2.4,
    },
}


def load_store() -> Dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not FLOORPLAN_FILE.exists():
        save_store(DEFAULT_CONFIG)
        return json.loads(json.dumps(DEFAULT_CONFIG))
    try:
        with open(FLOORPLAN_FILE, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        merged = json.loads(json.dumps(DEFAULT_CONFIG))
        for k, v in loaded.items():
            if isinstance(v, dict) and isinstance(merged.get(k), dict):
                merged[k].update(v)
            else:
                merged[k] = v
        return merged
    except Exception:
        return json.loads(json.dumps(DEFAULT_CONFIG))


def save_store(cfg: Dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = FLOORPLAN_FILE.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    tmp.replace(FLOORPLAN_FILE)


def load_baseline() -> Dict[str, Any]:
    if not BASELINE_FILE.exists():
        return {}
    try:
        with open(BASELINE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_baseline(data: Dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = BASELINE_FILE.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    tmp.replace(BASELINE_FILE)


def load_traffic_grid() -> Optional[Dict[str, Any]]:
    if not TRAFFIC_FILE.exists():
        return None
    try:
        with open(TRAFFIC_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def save_traffic_grid(data: Dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = TRAFFIC_FILE.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    tmp.replace(TRAFFIC_FILE)
