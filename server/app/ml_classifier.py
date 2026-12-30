import json
import pickle
import time
from collections import Counter, deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.storage import DATA_DIR, ML_DATASET_FILE, ML_MODEL_FILE

ML_LABELS = {
    "empty": "Empty room",
    "person_still": "1 Person still",
    "person_walking": "Person walking",
    "multi_people": "Multiple people",
    "pet": "Pet (cat / dog)",
    "microwave": "Microwave / RF interference",
}

# Fixed canonical 6 undirected edges of the 4-node quadrilateral (N0..N3)
CANONICAL_EDGES: List[Tuple[int, int]] = [
    (0, 1), (0, 2), (0, 3),
    (1, 2), (1, 3), (2, 3),
]

FEATURE_VERSION = 2
N_FEATURES_V2 = 72  # 6 edges * 10 features + 12 global spatio-temporal features

# Physically grounded HMM transition weights between canonical scene labels
# (high persistence; low direct empty<->person_still jump without walking; microwave reachable from any state)
_HMM_TRANS_PRIORS: Dict[Tuple[str, str], float] = {
    ("empty", "person_still"): 0.015,
    ("person_still", "empty"): 0.020,
    ("empty", "multi_people"): 0.010,
    ("multi_people", "empty"): 0.015,
    ("empty", "person_walking"): 0.055,
    ("person_walking", "empty"): 0.055,
    ("person_walking", "person_still"): 0.060,
    ("person_still", "person_walking"): 0.060,
    ("person_walking", "multi_people"): 0.055,
    ("multi_people", "person_walking"): 0.055,
    ("person_still", "multi_people"): 0.030,
    ("multi_people", "person_still"): 0.035,
    ("empty", "pet"): 0.050,
    ("pet", "empty"): 0.055,
}


class SceneMlClassifier:
    """Spatio-temporal ML v2 scene classifier with leak-free CV and HMM probability smoothing."""

    def __init__(self):
        self.model = None
        self.classes_: List[str] = []
        self.accuracy: Optional[float] = None
        self.trained_at: Optional[float] = None
        self.model_name: str = ""
        self.cv_mode: str = ""
        self.n_features_: int = N_FEATURES_V2
        self.sample_counts: Dict[str, int] = {}
        self.sessions_per_class: Dict[str, int] = {}

        # Short rolling 3s history per canonical edge for temporal dynamics features (~10 Hz -> 32 ticks)
        self._edge_din_hist: Dict[Tuple[int, int], deque] = {e: deque(maxlen=32) for e in CANONICAL_EDGES}
        self._edge_est_hist: Dict[Tuple[int, int], deque] = {e: deque(maxlen=32) for e in CANONICAL_EDGES}

        # Active recording session
        self.rec_label: Optional[str] = None
        self.rec_session_id: Optional[str] = None
        self.rec_until: float = 0.0
        self.rec_added: int = 0
        self._last_rec_sample: float = 0.0

        # Live inference output (HMM-smoothed + raw)
        self.pred_label: Optional[str] = None
        self.pred_confidence: float = 0.0
        self.pred_probs: Dict[str, float] = {}
        self.raw_pred_label: Optional[str] = None
        self.raw_pred_probs: Dict[str, float] = {}
        self._hmm_belief: Optional[np.ndarray] = None
        self._hmm_trans: Optional[np.ndarray] = None

        self._load_counts()
        self._load_model()

    def _build_hmm_matrix(self, classes: List[str]) -> np.ndarray:
        k = len(classes)
        mat = np.full((k, k), 0.03, dtype=np.float64)
        for i, ci in enumerate(classes):
            for j, cj in enumerate(classes):
                if i == j:
                    mat[i, j] = 0.84
                elif (ci, cj) in _HMM_TRANS_PRIORS:
                    mat[i, j] = _HMM_TRANS_PRIORS[(ci, cj)]
                elif cj == "microwave" or ci == "microwave":
                    mat[i, j] = 0.045
        mat /= np.sum(mat, axis=1, keepdims=True)
        return mat

    def _load_counts(self) -> None:
        c: Counter = Counter()
        sess: Dict[str, set] = {}
        last_ts_by_lbl: Dict[str, float] = {}
        auto_sid_by_lbl: Dict[str, int] = {}

        if ML_DATASET_FILE.exists():
            try:
                with open(ML_DATASET_FILE, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        lbl = row.get("label")
                        if not lbl:
                            continue
                        c[lbl] += 1
                        sid = row.get("session_id")
                        if not sid:
                            ts = float(row.get("ts", 0.0))
                            prev = last_ts_by_lbl.get(lbl)
                            if prev is None or (ts - prev) > 4.0:
                                auto_sid_by_lbl[lbl] = auto_sid_by_lbl.get(lbl, 0) + 1
                            last_ts_by_lbl[lbl] = ts
                            sid = f"auto_{lbl}_{auto_sid_by_lbl[lbl]}"
                        sess.setdefault(lbl, set()).add(sid)
            except Exception:
                pass
        self.sample_counts = dict(c)
        self.sessions_per_class = {k: len(v) for k, v in sess.items()}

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
            self.model_name = str(bundle.get("model_name", type(self.model).__name__))
            self.cv_mode = str(bundle.get("cv_mode", "legacy"))
            self.n_features_ = int(bundle.get("n_features", getattr(self.model, "n_features_in_", N_FEATURES_V2)))
            self._hmm_trans = self._build_hmm_matrix(self.classes_)
            self._hmm_belief = None
        except Exception:
            self.model = None

    def extract_features_v2(
        self,
        edge_metrics: Dict[Tuple[int, int], Dict[str, float]],
        ble_nearby: int,
        rf_score: float = 0.0,
    ) -> List[float]:
        """Builds a 72-element spatio-temporal feature vector across the 6 canonical edges + global aggregates."""
        feats: List[float] = []
        ests, dins, sub_corrs, br_snrs, ratio_stds = [], [], [], [], []
        active_edges = 0

        for edge in CANONICAL_EDGES:
            m = edge_metrics.get(edge)
            d_hist = self._edge_din_hist[edge]
            e_hist = self._edge_est_hist[edge]
            if m:
                active_edges += 1
                est = float(m.get("est", 0.0))
                din = float(m.get("din", 0.0))
                br = float(m.get("breath", 0.0))
                wk = float(m.get("walk", 0.0))
                fs = float(m.get("fast", 0.0))
                pj = float(m.get("pj", 0.0))
                sc = float(m.get("sub_corr", 0.0))
                asym = float(m.get("bidir_asym", 0.0))
                br_snr = float(m.get("breath_snr", 0.0))
                r_std = float(m.get("ratio_std", 0.0))

                d_hist.append(din)
                e_hist.append(est)
                din_std_3s = float(np.std(d_hist)) if len(d_hist) >= 4 else 0.0
                est_p90_3s = float(np.percentile(e_hist, 90)) if len(e_hist) >= 4 else est

                ests.append(est)
                dins.append(din)
                sub_corrs.append(sc)
                br_snrs.append(br_snr)
                ratio_stds.append(r_std)
                feats.extend([est, din, br, wk, fs, pj, sc, asym, din_std_3s, est_p90_3s])
            else:
                feats.extend([0.0] * 10)

        max_est = float(np.max(ests)) if ests else 0.0
        mean_est = float(np.mean(ests)) if ests else 0.0
        med_est = float(np.median(ests)) if ests else 0.0
        max_din = float(np.max(dins)) if dins else 0.0
        mean_din = float(np.mean(dins)) if dins else 0.0
        frac_spike = float(sum(1 for d in dins if d > 1.5)) / max(1, active_edges)
        spatial_conc = max_est / (med_est + 0.15) if ests else 0.0

        feats.extend([
            max_est,
            mean_est,
            max_din,
            mean_din,
            frac_spike,
            float(active_edges) / 6.0,
            min(15.0, spatial_conc),
            float(np.mean(sub_corrs)) if sub_corrs else 0.0,
            float(np.max(br_snrs)) if br_snrs else 0.0,
            float(min(10, ble_nearby)) / 10.0,
            float(rf_score),
            float(np.mean(ratio_stds)) if ratio_stds else 0.0,
        ])
        return [round(x, 4) for x in feats]

    def extract_features_v1(self, edge_metrics: Dict[Tuple[int, int], Dict[str, float]], ble_nearby: int) -> List[float]:
        """Legacy 42-feature layout kept for inference compatibility with pre-v2 saved models."""
        feats: List[float] = []
        ests, dins = [], []
        active_edges = 0
        for edge in CANONICAL_EDGES:
            m = edge_metrics.get(edge)
            if m:
                active_edges += 1
                est = float(m.get("est", 0.0))
                din = float(m.get("din", 0.0))
                ests.append(est)
                dins.append(din)
                feats.extend([
                    est, din,
                    float(m.get("breath", 0.0)),
                    float(m.get("walk", 0.0)),
                    float(m.get("fast", 0.0)),
                    float(m.get("pj", 0.0)),
                ])
            else:
                feats.extend([0.0] * 6)
        feats.extend([
            float(np.max(ests)) if ests else 0.0,
            float(np.mean(ests)) if ests else 0.0,
            float(np.max(dins)) if dins else 0.0,
            float(np.mean(dins)) if dins else 0.0,
            float(sum(1 for d in dins if d > 1.5)) / max(1, active_edges),
            float(min(10, ble_nearby)),
        ])
        return [round(x, 4) for x in feats]

    def start_recording(self, label: str, duration_s: float = 15.0) -> Dict[str, Any]:
        if label not in ML_LABELS:
            return {"ok": False, "error": f"Unknown label: {label}"}
        now = time.time()
        self.rec_label = label
        self.rec_session_id = f"{label}_{int(now * 1000)}"
        self.rec_until = now + max(5.0, min(120.0, duration_s))
        self.rec_added = 0
        self._last_rec_sample = 0.0
        return {"ok": True, "label": label, "session_id": self.rec_session_id, "duration_s": duration_s}

    def stop_recording(self) -> None:
        self.rec_label = None
        self.rec_session_id = None
        self.rec_until = 0.0

    def tick(
        self,
        edge_metrics: Dict[Tuple[int, int], Dict[str, float]],
        ble_nearby: int,
        now: float,
        rf_score: float = 0.0,
    ) -> None:
        if not edge_metrics:
            return
        feats_v2 = self.extract_features_v2(edge_metrics, ble_nearby, rf_score=rf_score)

        # 1) Append labeled training sample at ~5 Hz if recording is active
        if self.rec_label is not None:
            if now >= self.rec_until:
                self.rec_label = None
                self.rec_session_id = None
            elif now - self._last_rec_sample >= 0.20:
                self._last_rec_sample = now
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                sid = self.rec_session_id or f"{self.rec_label}_{int(now)}"
                with open(ML_DATASET_FILE, "a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "ts": round(now, 2),
                        "session_id": sid,
                        "fv": FEATURE_VERSION,
                        "label": self.rec_label,
                        "x": feats_v2,
                    }) + "\n")
                self.sample_counts[self.rec_label] = self.sample_counts.get(self.rec_label, 0) + 1
                if self.rec_added == 0:
                    self.sessions_per_class[self.rec_label] = self.sessions_per_class.get(self.rec_label, 0) + 1
                self.rec_added += 1

        # 2) Run live inference + HMM temporal probability smoothing
        if self.model is not None and self.classes_:
            try:
                in_feats = feats_v2 if self.n_features_ == N_FEATURES_V2 else self.extract_features_v1(edge_metrics, ble_nearby)
                if len(in_feats) != self.n_features_:
                    return
                probs = np.asarray(self.model.predict_proba(np.array([in_feats], dtype=np.float32))[0], dtype=np.float64)
                probs = np.clip(probs, 1e-4, 1.0)
                probs /= float(np.sum(probs))

                raw_idx = int(np.argmax(probs))
                self.raw_pred_label = str(self.classes_[raw_idx])
                self.raw_pred_probs = {str(c): round(float(p), 3) for c, p in zip(self.classes_, probs)}

                # Laplace-regularized likelihood prevents overconfident 0.0/1.0 tree leaves (10000:1 odds)
                # from overriding the HMM persistence prior on a single 100 ms glitch frame
                k_cls = len(self.classes_)
                like = (probs + 0.05) / (1.0 + 0.05 * k_cls)

                # Discrete-time HMM Bayesian filter prevents transient single-tick class flicker
                if self._hmm_trans is None or self._hmm_trans.shape[0] != k_cls:
                    self._hmm_trans = self._build_hmm_matrix(self.classes_)
                if self._hmm_belief is None or len(self._hmm_belief) != k_cls:
                    belief = probs.copy()
                else:
                    prior = self._hmm_belief @ self._hmm_trans
                    belief = prior * np.power(like, 0.75)
                    s = float(np.sum(belief))
                    belief = (belief / s) if s > 1e-12 else probs.copy()
                self._hmm_belief = belief

                idx = int(np.argmax(belief))
                self.pred_label = str(self.classes_[idx])
                self.pred_confidence = round(float(belief[idx]), 3)
                self.pred_probs = {str(c): round(float(p), 3) for c, p in zip(self.classes_, belief)}
            except Exception:
                pass

    def _purged_temporal_cv(
        self,
        clf_factory,
        X_arr: np.ndarray,
        y_arr: np.ndarray,
        ts_arr: np.ndarray,
        purge_s: float = 10.0,
    ) -> Tuple[Optional[float], str]:
        """Leak-free temporal block CV with purge gap exceeding the FFT sliding window."""
        n = len(y_arr)
        classes = sorted(set(y_arr.tolist()))
        n_splits = 3
        fold_ids = np.full(n, -1, dtype=np.int32)
        for cls in classes:
            idxs = np.where(y_arr == cls)[0]
            idxs = idxs[np.argsort(ts_arr[idxs])]
            for b, chunk in enumerate(np.array_split(idxs, n_splits)):
                fold_ids[chunk] = b

        scores: List[float] = []
        used_short_gap = False
        for b in range(n_splits):
            test_mask = (fold_ids == b)
            if not np.any(test_mask):
                continue
            train_mask = np.zeros(n, dtype=bool)
            for cls in classes:
                c_test = np.where(test_mask & (y_arr == cls))[0]
                c_other = np.where((~test_mask) & (y_arr == cls))[0]
                if len(c_test) == 0 or len(c_other) == 0:
                    continue
                t_lo = float(np.min(ts_arr[c_test]))
                t_hi = float(np.max(ts_arr[c_test]))
                c_all_ts = ts_arr[y_arr == cls]
                span = float(np.max(c_all_ts) - np.min(c_all_ts))
                gap = purge_s
                if span < purge_s * 2.2:
                    gap = max(2.0, span * 0.30)
                    used_short_gap = True
                keep = c_other[(ts_arr[c_other] < t_lo - gap) | (ts_arr[c_other] > t_hi + gap)]
                train_mask[keep] = True

            if len(set(y_arr[train_mask].tolist())) < len(classes) or np.sum(train_mask) < len(classes) * 2:
                continue
            m = clf_factory()
            m.fit(X_arr[train_mask], y_arr[train_mask])
            preds = m.predict(X_arr[test_mask])
            scores.append(float(np.mean(preds == y_arr[test_mask])))

        if not scores:
            return None, "insufficient_temporal_span"
        mode = "purged_temporal_short" if used_short_gap else "purged_temporal_10s"
        return round(float(np.mean(scores)), 3), mode

    def train(self) -> Dict[str, Any]:
        if not ML_DATASET_FILE.exists():
            return {"ok": False, "error": "No recorded samples yet. Record at least 2 classes first."}

        rows = []
        last_ts_by_lbl: Dict[str, float] = {}
        auto_sid_by_lbl: Dict[str, int] = {}
        with open(ML_DATASET_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "x" in row and "label" in row:
                    lbl = str(row["label"])
                    ts = float(row.get("ts", 0.0))
                    sid = row.get("session_id")
                    if not sid:
                        prev = last_ts_by_lbl.get(lbl)
                        if prev is None or (ts - prev) > 4.0:
                            auto_sid_by_lbl[lbl] = auto_sid_by_lbl.get(lbl, 0) + 1
                        last_ts_by_lbl[lbl] = ts
                        sid = f"auto_{lbl}_{auto_sid_by_lbl[lbl]}"
                    rows.append((row["x"], lbl, sid, ts))

        # Prefer v2 (72-feature) samples when present across >=2 classes; else fall back to most common length
        v2_rows = [r for r in rows if len(r[0]) == N_FEATURES_V2]
        if len(set(r[1] for r in v2_rows)) >= 2 and len(v2_rows) >= 20:
            active_rows = v2_rows
            n_feat = N_FEATURES_V2
        else:
            len_counts = Counter(len(r[0]) for r in rows)
            if not len_counts:
                return {"ok": False, "error": "No valid feature rows in dataset."}
            n_feat = len_counts.most_common(1)[0][0]
            active_rows = [r for r in rows if len(r[0]) == n_feat]

        X = [r[0] for r in active_rows]
        y = [r[1] for r in active_rows]
        groups = [r[2] for r in active_rows]
        ts_list = [r[3] for r in active_rows]

        classes = sorted(set(y))
        if len(classes) < 2:
            return {"ok": False, "error": f"At least 2 recorded classes are required (currently: {classes})."}
        if len(X) < 20:
            return {"ok": False, "error": f"Too few samples ({len(X)}). Record at least 10-15 s per class."}

        from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
        from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

        X_arr = np.array(X, dtype=np.float32)
        y_arr = np.array(y)
        g_arr = np.array(groups)
        ts_arr = np.array(ts_list, dtype=np.float64)

        sess_by_cls: Dict[str, set] = {}
        for lbl, sid in zip(y, groups):
            sess_by_cls.setdefault(lbl, set()).add(sid)
        min_sessions = min(len(v) for v in sess_by_cls.values())

        candidates = [
            (
                "ExtraTrees",
                lambda: ExtraTreesClassifier(
                    n_estimators=120,
                    max_depth=12,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
            (
                "HistGradientBoosting",
                lambda: HistGradientBoostingClassifier(
                    max_iter=100,
                    max_depth=6,
                    learning_rate=0.08,
                    l2_regularization=1.0,
                    min_samples_leaf=max(3, min(12, len(X) // 15)),
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]

        best_name = candidates[0][0]
        best_factory = candidates[0][1]
        best_acc: Optional[float] = None
        cv_mode = "insufficient_sessions"

        for cname, factory in candidates:
            acc: Optional[float] = None
            mode = "insufficient_sessions"
            if min_sessions >= 2:
                n_splits = min(5, min_sessions)
                try:
                    sgkf = StratifiedGroupKFold(n_splits=n_splits)
                    scores = cross_val_score(factory(), X_arr, y_arr, cv=sgkf, groups=g_arr)
                    acc = round(float(np.mean(scores)), 3)
                    mode = f"session_grouped_{n_splits}fold"
                except Exception:
                    acc = None
            if acc is None:
                acc, mode = self._purged_temporal_cv(factory, X_arr, y_arr, ts_arr, purge_s=10.0)

            if acc is not None and (best_acc is None or acc > best_acc):
                best_acc = acc
                best_name = cname
                best_factory = factory
                cv_mode = mode
            elif best_acc is None:
                cv_mode = mode

        clf = best_factory()
        clf.fit(X_arr, y_arr)

        self.model = clf
        self.classes_ = list(clf.classes_)
        self.accuracy = best_acc
        self.model_name = best_name
        self.cv_mode = cv_mode
        self.n_features_ = n_feat
        self.trained_at = time.time()
        self._hmm_trans = self._build_hmm_matrix(self.classes_)
        self._hmm_belief = None
        self._load_counts()

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(ML_MODEL_FILE, "wb") as f:
            pickle.dump({
                "model": self.model,
                "classes": self.classes_,
                "accuracy": self.accuracy,
                "model_name": self.model_name,
                "cv_mode": self.cv_mode,
                "n_features": self.n_features_,
                "trained_at": self.trained_at,
            }, f)

        return {
            "ok": True,
            "samples": len(X),
            "n_features": n_feat,
            "model_name": self.model_name,
            "cv_mode": self.cv_mode,
            "sessions_per_class": {k: len(v) for k, v in sess_by_cls.items()},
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
            self.model_name = ""
            self.cv_mode = ""
            self.pred_label = None
            self.pred_confidence = 0.0
            self.pred_probs = {}
            self.raw_pred_label = None
            self.raw_pred_probs = {}
            self._hmm_belief = None
            self.sample_counts = {}
            self.sessions_per_class = {}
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
            "sessions_per_class": self.sessions_per_class,
            "trained": self.model is not None,
            "model_name": self.model_name,
            "cv_mode": self.cv_mode,
            "classes": self.classes_,
            "accuracy": self.accuracy,
            "prediction": self.pred_label,
            "prediction_text": ML_LABELS.get(self.pred_label, "") if self.pred_label else "",
            "confidence": self.pred_confidence,
            "probs": self.pred_probs,
            "raw_prediction": self.raw_pred_label,
        }
