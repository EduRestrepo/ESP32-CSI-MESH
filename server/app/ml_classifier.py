import json
import pickle
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.storage import DATA_DIR, ML_DATASET_FILE, ML_MODEL_FILE

ML_LABELS = {
    "empty": "Sala vacía",
    "person_still": "1 Persona quieta",
    "person_walking": "Persona caminando",
    "multi_people": "Varias personas",
    "pet": "Mascota (gato / perro)",
    "microwave": "Microondas / Interferencia RF",
}

# Fixed canonical 6 undirected edges of the 4-node quadrilateral (N0..N3)
CANONICAL_EDGES: List[Tuple[int, int]] = [
    (0, 1), (0, 2), (0, 3),
    (1, 2), (1, 3), (2, 3),
]


class SceneMlClassifier:
    """Lightweight RandomForest scene classifier trainable directly from live home recordings."""

    def __init__(self):
        self.model = None
        self.classes_: List[str] = []
        self.accuracy: Optional[float] = None
        self.trained_at: Optional[float] = None
        self.sample_counts: Dict[str, int] = {}

        # Active recording session
        self.rec_label: Optional[str] = None
        self.rec_until: float = 0.0
        self.rec_added: int = 0
        self._last_rec_sample: float = 0.0

        # Live inference output
        self.pred_label: Optional[str] = None
        self.pred_confidence: float = 0.0
        self.pred_probs: Dict[str, float] = {}

        self._load_counts()
        self._load_model()

    def _load_counts(self) -> None:
        c: Counter = Counter()
        if ML_DATASET_FILE.exists():
            try:
                with open(ML_DATASET_FILE, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        lbl = row.get("label")
                        if lbl:
                            c[lbl] += 1
            except Exception:
                pass
        self.sample_counts = dict(c)

    def _load_model(self) -> None:
        if not ML_MODEL_FILE.exists():
            return
        try:
            with open(ML_MODEL_FILE, "rb") as f:
                bundle = pickle.load(f)
            self.model = bundle["model"]
            self.classes_ = list(bundle["classes"])
            self.accuracy = bundle.get("accuracy")
            self.trained_at = bundle.get("trained_at")
        except Exception:
            self.model = None

    def extract_features(self, edge_metrics: Dict[Tuple[int, int], Dict[str, float]], ble_nearby: int) -> List[float]:
        """Builds a fixed 42-element feature vector across the 6 canonical edges + global aggregates."""
        feats: List[float] = []
        ests, dins, breaths, walks, fasts, pjs = [], [], [], [], [], []
        active_edges = 0

        for edge in CANONICAL_EDGES:
            m = edge_metrics.get(edge)
            if m:
                active_edges += 1
                est = float(m["est"])
                din = float(m["din"])
                br = float(m["breath"])
                wk = float(m["walk"])
                fs = float(m["fast"])
                pj = float(m["pj"])
                ests.append(est); dins.append(din); breaths.append(br)
                walks.append(wk); fasts.append(fs); pjs.append(pj)
                feats.extend([est, din, br, wk, fs, pj])
            else:
                feats.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        # 6 global summary features (captures simultaneous RF spikes, spread, and BLE correlation)
        feats.append(float(np.max(ests)) if ests else 0.0)
        feats.append(float(np.mean(ests)) if ests else 0.0)
        feats.append(float(np.max(dins)) if dins else 0.0)
        feats.append(float(np.mean(dins)) if dins else 0.0)
        feats.append(float(sum(1 for d in dins if d > 1.5)) / max(1, active_edges))  # fraction of edges spiking simultaneously
        feats.append(float(min(10, ble_nearby)))
        return [round(x, 4) for x in feats]

    def start_recording(self, label: str, duration_s: float = 15.0) -> Dict[str, Any]:
        if label not in ML_LABELS:
            return {"ok": False, "error": f"Etiqueta desconocida: {label}"}
        self.rec_label = label
        self.rec_until = time.time() + max(5.0, min(60.0, duration_s))
        self.rec_added = 0
        self._last_rec_sample = 0.0
        return {"ok": True, "label": label, "duration_s": duration_s}

    def stop_recording(self) -> None:
        self.rec_label = None
        self.rec_until = 0.0

    def tick(self, edge_metrics: Dict[Tuple[int, int], Dict[str, float]], ble_nearby: int, now: float) -> None:
        if not edge_metrics:
            return
        feats = self.extract_features(edge_metrics, ble_nearby)

        # 1) Append labeled training sample at ~5 Hz if recording is active
        if self.rec_label is not None:
            if now >= self.rec_until:
                self.rec_label = None
            elif now - self._last_rec_sample >= 0.20:
                self._last_rec_sample = now
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                with open(ML_DATASET_FILE, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"ts": round(now, 2), "label": self.rec_label, "x": feats}) + "\n")
                self.sample_counts[self.rec_label] = self.sample_counts.get(self.rec_label, 0) + 1
                self.rec_added += 1

        # 2) Run live inference if a trained model exists
        if self.model is not None:
            try:
                probs = self.model.predict_proba(np.array([feats], dtype=np.float32))[0]
                idx = int(np.argmax(probs))
                self.pred_label = str(self.classes_[idx])
                self.pred_confidence = round(float(probs[idx]), 3)
                self.pred_probs = {str(c): round(float(p), 3) for c, p in zip(self.classes_, probs)}
            except Exception:
                pass

    def train(self) -> Dict[str, Any]:
        if not ML_DATASET_FILE.exists():
            return {"ok": False, "error": "No hay muestras grabadas aún. Graba al menos 2 clases primero."}
        X, y = [], []
        with open(ML_DATASET_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "x" in row and "label" in row:
                    X.append(row["x"])
                    y.append(row["label"])

        classes = sorted(set(y))
        if len(classes) < 2:
            return {"ok": False, "error": f"Necesitas al menos 2 clases grabadas (ahora solo tienes: {classes})."}
        if len(X) < 20:
            return {"ok": False, "error": f"Muy pocas muestras ({len(X)}). Graba al menos 10–15 s por clase."}

        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import cross_val_score

        X_arr = np.array(X, dtype=np.float32)
        y_arr = np.array(y)

        clf = RandomForestClassifier(
            n_estimators=80,
            max_depth=10,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        # Estimate accuracy via stratified CV when each class has >=3 samples
        counts = Counter(y)
        min_cls = min(counts.values())
        acc = None
        if min_cls >= 3:
            cv = min(5, min_cls)
            scores = cross_val_score(clf, X_arr, y_arr, cv=cv)
            acc = round(float(np.mean(scores)), 3)

        clf.fit(X_arr, y_arr)
        self.model = clf
        self.classes_ = list(clf.classes_)
        self.accuracy = acc
        self.trained_at = time.time()

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(ML_MODEL_FILE, "wb") as f:
            pickle.dump({
                "model": self.model,
                "classes": self.classes_,
                "accuracy": self.accuracy,
                "trained_at": self.trained_at,
            }, f)

        return {
            "ok": True,
            "samples": len(X),
            "classes": self.classes_,
            "accuracy": self.accuracy,
        }

    def clear_dataset(self, label: Optional[str] = None) -> Dict[str, Any]:
        if label is None:
            if ML_DATASET_FILE.exists():
                ML_DATASET_FILE.unlink()
            if ML_MODEL_FILE.exists():
                ML_MODEL_FILE.unlink()
            self.model = None
            self.classes_ = []
            self.accuracy = None
            self.pred_label = None
            self.pred_confidence = 0.0
            self.pred_probs = {}
            self.sample_counts = {}
            return {"ok": True}

        if ML_DATASET_FILE.exists():
            kept = []
            with open(ML_DATASET_FILE, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("label") != label:
                        kept.append(line)
            with open(ML_DATASET_FILE, "w", encoding="utf-8") as f:
                f.writelines(kept)
        self._load_counts()
        return {"ok": True, "sample_counts": self.sample_counts}

    def status(self, now: float) -> Dict[str, Any]:
        rec_rem = max(0.0, round(self.rec_until - now, 1)) if self.rec_label else 0.0
        return {
            "labels": ML_LABELS,
            "recording": self.rec_label,
            "recording_remaining_s": rec_rem,
            "recording_added": self.rec_added,
            "sample_counts": self.sample_counts,
            "trained": self.model is not None,
            "classes": self.classes_,
            "accuracy": self.accuracy,
            "prediction": self.pred_label,
            "prediction_text": ML_LABELS.get(self.pred_label, "") if self.pred_label else "",
            "confidence": self.pred_confidence,
            "probs": self.pred_probs,
        }
