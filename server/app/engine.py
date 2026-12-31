import math
import struct
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import lombscargle

from app.ml_classifier import CANONICAL_EDGES, SceneMlClassifier
from app.storage import (
    load_baseline,
    load_traffic_grid,
    save_baseline,
    save_traffic_grid,
)

PROTO_MAGIC = 0xC51E
PROTO_VERSION = 1

UDP_CSI_LINK = 0x10
UDP_BLE_BATCH = 0x11
UDP_NODE_HEART = 0x12

CSI_FLAG_V2_METRICS = 0x10

NUM_SUBCARRIERS = 32
GRID_W = 40
GRID_H = 30

# Struct formats matching firmware/include/protocol.h (#pragma pack(1))
FMT_HEADER = "<HBBI"
FMT_CSI_PKT = "<HBBIBB" + "BBbbHHHHBBH32B"      # 58 bytes
FMT_BLE_HDR = "<HBBIBB"                          # 10 bytes
FMT_BLE_ITEM = "<6BbBbBH"                        # 12 bytes
FMT_HEARTBEAT = "<HBBIBBBBb6BHII"                # 29 bytes

# Precomputed angular frequency grids for Lomb-Scargle (fine 0.30 RPM breathing grid)
_BREATH_FREQS = np.linspace(0.15, 0.55, 81, dtype=np.float64)
_BREATH_ANG_FREQS = 2.0 * np.pi * _BREATH_FREQS
_MOTION_FREQS = np.linspace(0.65, 6.50, 96, dtype=np.float64)
_MOTION_ANG_FREQS = 2.0 * np.pi * _MOTION_FREQS

BLE_VENDORS = {
    0x004C: "Apple",
    0x0075: "Samsung",
    0x0157: "Anhui Huami / Xiaomi",
    0x038F: "Xiaomi",
    0x00E0: "Google",
    0x0006: "Microsoft",
    0x0087: "Garmin",
    0x0131: "Cypress",
    0x02E5: "Espressif",
    0x0059: "Nordic",
    0x0171: "Amazon",
    0x0310: "Fitbit",
    0x067C: "Tile",
}


def mac_str(raw6: Tuple[int, ...]) -> str:
    return ":".join(f"{b:02X}" for b in raw6)


def _segments_intersect(
    ax: float, ay: float, bx: float, by: float,
    cx: float, cy: float, dx: float, dy: float,
) -> bool:
    """Exact 2D line-segment intersection test (used for wall-aware RTI & Kalman)."""
    def orient(px: float, py: float, qx: float, qy: float, rx: float, ry: float) -> float:
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)

    o1 = orient(ax, ay, bx, by, cx, cy)
    o2 = orient(ax, ay, bx, by, dx, dy)
    o3 = orient(cx, cy, dx, dy, ax, ay)
    o4 = orient(cx, cy, dx, dy, bx, by)
    return (o1 * o2 < 0.0) and (o3 * o4 < 0.0)


def _count_walls_crossed(
    ax: float, ay: float, bx: float, by: float, walls: List[Dict[str, Any]]
) -> int:
    cnt = 0
    for w in walls:
        if _segments_intersect(
            ax, ay, bx, by,
            float(w["x1"]), float(w["y1"]), float(w["x2"]), float(w["y2"]),
        ):
            cnt += 1
    return cnt


@dataclass
class LinkState:
    key: str
    tx_node: int
    rx_node: int
    empty_baseline: Optional[np.ndarray] = None
    dynamic_baseline: Optional[np.ndarray] = None
    sub_weights: np.ndarray = field(default_factory=lambda: np.full(NUM_SUBCARRIERS, 1.0 / NUM_SUBCARRIERS, dtype=np.float32))
    calibrating_samples: List[np.ndarray] = field(default_factory=list)
    calibrating_rssi: List[float] = field(default_factory=list)
    calibrating_ratio: List[float] = field(default_factory=list)
    empty_rssi: Optional[float] = None
    rssi_nf: float = 1.5
    empty_ratio_std: float = 0.0
    noise_floor_static: float = 0.8
    noise_floor_dyn: float = 0.7

    # Hampel outlier filter windows (7-sample rolling median + MAD)
    hampel_sub_win: deque = field(default_factory=lambda: deque(maxlen=7))
    hampel_rssi_win: deque = field(default_factory=lambda: deque(maxlen=7))

    last_amp: np.ndarray = field(default_factory=lambda: np.zeros(NUM_SUBCARRIERS, dtype=np.float32))
    rssi: float = -70.0
    noise_floor: float = -95.0
    multipath_spread: float = 0.0
    phase_jitter: float = 0.0
    ratio_std: float = 0.0
    v2_metrics: bool = False
    channel: int = 0
    seq: int = 0
    pkt_count: int = 0
    last_ts: float = 0.0
    last_cap_ts: float = 0.0

    # Long circular buffers (up to ~20s at 25 Hz) for PCA + Lomb-Scargle respiration & motion
    delta_hist: deque = field(default_factory=lambda: deque(maxlen=500))
    ts_hist: deque = field(default_factory=lambda: deque(maxlen=500))
    sub_hist: deque = field(default_factory=lambda: deque(maxlen=500))
    dyn_hist: deque = field(default_factory=lambda: deque(maxlen=80))

    static_shift: float = 0.0
    static_smooth: float = 0.0
    dynamic_delta: float = 0.0
    dynamic_smooth: float = 0.0
    delta: float = 0.0
    delta_smooth: float = 0.0
    recent_din_peak: float = 0.0
    still_no_breath_since: float = 0.0
    fs_hz: float = 0.0
    sub_corr: float = 0.0
    breath_energy: float = 0.0
    breath_snr: float = 0.0
    breath_acorr: float = 0.0
    raw_breath_rpm: float = 0.0
    breath_rpm: float = 0.0
    walk_energy: float = 0.0
    fast_energy: float = 0.0
    fan_score: float = 0.0
    classification: str = "EMPTY"
    spectrum_freqs: List[float] = field(default_factory=list)
    spectrum_mags: List[float] = field(default_factory=list)


@dataclass
class NodeRuntime:
    node_id: int
    chip_type: str = "ESP32"
    channel: int = 0
    is_master: bool = False
    sta_rssi: int = 0
    mac: str = ""
    free_heap_kb: int = 0
    csi_rx_total: int = 0
    ble_seen_total: int = 0
    last_seen: float = 0.0
    simulated: bool = False


@dataclass
class BleDeviceRuntime:
    mac: str
    vendor: str = "Unknown"
    addr_type: int = 0
    tx_power: int = -58
    rssi_by_node: Dict[int, float] = field(default_factory=dict)
    ts_by_node: Dict[int, float] = field(default_factory=dict)
    rssi_hist: deque = field(default_factory=lambda: deque(maxlen=25))
    last_seen: float = 0.0
    est_x: Optional[float] = None
    est_y: Optional[float] = None
    est_dist_m: Optional[float] = None


@dataclass
class TrackedTarget:
    """Full 4x4 Constant-Velocity Kalman Filter target with Mahalanobis gating & wall safety."""
    track_id: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    # Full 4x4 covariance matrix P over state [x, y, vx, vy]
    P: np.ndarray = field(default_factory=lambda: np.diag([0.8, 0.8, 1.0, 1.0]).astype(np.float64))
    kind: str = "PERSON_MOVING"
    confidence: float = 0.5
    zone: str = "General area"
    breath_rpm: float = 0.0
    ble_name: str = ""
    hits: int = 1
    confirmed: bool = False
    last_seen: float = 0.0
    last_pred_ts: float = 0.0
    trail: deque = field(default_factory=lambda: deque(maxlen=22))

    def predict(self, now: float, rw: float, rh: float, walls: Optional[List[Dict[str, Any]]] = None) -> None:
        dt = max(0.02, min(0.5, now - self.last_pred_ts)) if self.last_pred_ts > 0 else 0.1
        self.last_pred_ts = now
        damp = 0.80

        F = np.array([
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, damp, 0.0],
            [0.0, 0.0, 0.0, damp],
        ], dtype=np.float64)
        q_pos = 0.22 * dt
        q_vel = 0.55 * dt
        Q = np.diag([q_pos, q_pos, q_vel, q_vel])

        state = np.array([self.x, self.y, self.vx, self.vy], dtype=np.float64)
        pred = F @ state

        # Physical human max indoor walking speed clamp (2.4 m/s)
        spd = math.hypot(float(pred[2]), float(pred[3]))
        if spd > 2.4:
            scale = 2.4 / spd
            pred[2] *= scale
            pred[3] *= scale

        nx = max(0.2, min(rw - 0.2, float(pred[0])))
        ny = max(0.2, min(rh - 0.2, float(pred[1])))
        # Do not let pure ballistic prediction coast through a solid wall
        if walls and _count_walls_crossed(self.x, self.y, nx, ny, walls) > 0:
            nx, ny = self.x, self.y
            pred[2] *= 0.2
            pred[3] *= 0.2

        self.x = round(nx, 2)
        self.y = round(ny, 2)
        self.vx = float(pred[2])
        self.vy = float(pred[3])
        self.P = F @ self.P @ F.T + Q

    def mahalanobis_dist(self, mx: float, my: float, r_meas: float = 0.30) -> float:
        S = self.P[:2, :2] + np.eye(2, dtype=np.float64) * r_meas
        innov = np.array([mx - self.x, my - self.y], dtype=np.float64)
        try:
            d2 = float(innov @ np.linalg.solve(S, innov))
            return math.sqrt(max(0.0, d2))
        except np.linalg.LinAlgError:
            return math.hypot(mx - self.x, my - self.y)

    def update(
        self,
        mx: float,
        my: float,
        now: float,
        rw: float,
        rh: float,
        still_req_hits: int = 4,
        r_meas: float = 0.28,
        is_aux_ble: bool = False,
        walls: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        dt = max(0.05, min(0.5, now - self.last_seen)) if self.last_seen > 0 else 0.1
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        R = np.eye(2, dtype=np.float64) * r_meas

        innov = np.array([mx - self.x, my - self.y], dtype=np.float64)
        max_step = max(0.75, 3.2 * dt) if not is_aux_ble else 0.45
        step_d = float(np.linalg.norm(innov))
        if step_d > max_step:
            innov *= max_step / step_d

        S = H @ self.P @ H.T + R
        try:
            K = self.P @ H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            K = np.zeros((4, 2), dtype=np.float64)
            K[0, 0] = K[1, 1] = 0.5

        state = np.array([self.x, self.y, self.vx, self.vy], dtype=np.float64)
        upd = state + K @ innov

        new_x = max(0.2, min(rw - 0.2, float(upd[0])))
        new_y = max(0.2, min(rh - 0.2, float(upd[1])))
        if walls and is_aux_ble and _count_walls_crossed(self.x, self.y, new_x, new_y, walls) > 0:
            return

        # Joseph-form covariance update preserves symmetry & positive definiteness
        I4 = np.eye(4, dtype=np.float64)
        IKH = I4 - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T
        self.P[0, 0] = max(0.14, self.P[0, 0])
        self.P[1, 1] = max(0.14, self.P[1, 1])

        self.vx = float(np.clip(upd[2], -2.4, 2.4))
        self.vy = float(np.clip(upd[3], -2.4, 2.4))
        self.x = round(new_x, 2)
        self.y = round(new_y, 2)

        if not is_aux_ble:
            self.hits += 1
            req_hits = 2 if self.kind == "PET" else (3 if self.kind == "PERSON_MOVING" else still_req_hits)
            if self.hits >= req_hits:
                self.confirmed = True
            self.last_seen = now
            self.last_pred_ts = now
            self.trail.append({"x": self.x, "y": self.y})


class CsiMeshEngine:
    def __init__(self, store: Dict[str, Any]):
        self.store = store
        self.links: Dict[str, LinkState] = {}
        self.nodes: Dict[int, NodeRuntime] = {}
        self.ble_devices: Dict[str, BleDeviceRuntime] = {}
        self.udp_rx_total: int = 0
        self.started_at: float = time.time()

        # Master monotonic clock alignment (for jitter-free capture timestamps)
        self._master_clock_offset: Optional[float] = None
        self._last_master_ms_raw: Optional[int] = None
        self._master_ms_wrap_offset: int = 0

        # Persisted per-link empty-room baselines loaded from disk
        self._saved_baselines: Dict[str, Any] = load_baseline()
        self._baseline_dirty: bool = False
        self._last_baseline_save: float = time.time()

        # Smart Quiet Calibration state ("Auto-Wait" for stillness before locking baseline)
        self.cal_state: str = "idle"
        self.cal_message: str = ""
        self.cal_started_at: float = 0.0
        self.cal_quiet_since: float = 0.0

        # RF 2.4 GHz Broadband / Microwave Interference detector
        self.rf_interference: bool = False
        self.rf_interference_score: float = 0.0
        self.rf_interference_until: float = 0.0
        self._rf_int_streak: int = 0

        # Multi-layer 2D RTI heatmaps & per-edge smoothed energies for Tikhonov + CLEAN
        self.heatmap = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        self.motion_heatmap = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        self.motion_map = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        self.still_map = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        self.pet_map = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        self._edge_ema_m: Dict[Tuple[int, int], float] = {}
        self._edge_ema_s: Dict[Tuple[int, int], float] = {}

        # Cached 2D grid, Wall-Aware Fresnel matrices & Woodbury Tikhonov factors
        self._grid_cache_key: Optional[Any] = None
        self._gx: Optional[np.ndarray] = None
        self._gy: Optional[np.ndarray] = None
        self._ble_gx: Optional[np.ndarray] = None
        self._ble_gy: Optional[np.ndarray] = None
        self._edge_w_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self._edge_geom_cache: Dict[Tuple[int, int], Tuple[float, float, float, float, float, float]] = {}
        self._edge_base_rn: Dict[Tuple[int, int], float] = {}
        self._tikh_B: Optional[np.ndarray] = None   # (1200, 6) = C_x @ W.T
        self._tikh_G: Optional[np.ndarray] = None   # (6, 6)    = W @ C_x @ W.T
        self._tikh_pairs: List[Tuple[int, int]] = []

        # 24-hour accumulated traffic heatmap (persisted periodically to disk)
        self.traffic_map = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        self._last_traffic_save: float = time.time()
        self._load_persisted_traffic()

        # 2D 4x4 Kalman multi-target tracker
        self.tracks: Dict[int, TrackedTarget] = {}
        self._next_track_id: int = 1

        # Block 2: ML v2 Spatio-Temporal Classifier + HMM
        self.ml = SceneMlClassifier()

        # Global fusion state
        self.global_class: str = "EMPTY"
        self.global_label: str = "Waiting for CSI packets..."
        self.global_motion: float = 0.0
        self.global_breath_rpm: float = 0.0
        self.unknown_presence: bool = False
        self.zone_occupancy: Dict[str, Dict[str, Any]] = {}
        self.motion_history: deque = deque(maxlen=160)

        # Optional demo simulator
        self.sim_enabled: bool = False
        self._sim_phase: float = 0.0
        self._sim_mode: str = "multi"

    def _load_persisted_traffic(self) -> None:
        saved = load_traffic_grid()
        if saved and isinstance(saved.get("grid"), list):
            arr = np.array(saved["grid"], dtype=np.float32)
            if arr.shape == (GRID_H, GRID_W):
                self.traffic_map = arr

    def clear_traffic_map(self) -> None:
        self.traffic_map = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        save_traffic_grid({"ts": round(time.time(), 1), "grid": np.round(self.traffic_map, 3).tolist()})

    def _persist_baselines(self) -> None:
        payload = {}
        for k, l in self.links.items():
            if l.empty_baseline is not None:
                payload[k] = {
                    "empty": [round(float(v), 3) for v in l.empty_baseline],
                    "weights": [round(float(v), 5) for v in l.sub_weights],
                    "empty_rssi": round(float(l.empty_rssi), 2) if l.empty_rssi is not None else None,
                    "rssi_nf": round(float(l.rssi_nf), 2),
                    "empty_ratio_std": round(float(l.empty_ratio_std), 3),
                    "nf_static": round(float(l.noise_floor_static), 3),
                    "nf_dyn": round(float(l.noise_floor_dyn), 3),
                    "ts": round(time.time(), 1),
                }
        if payload:
            self._saved_baselines.update(payload)
            save_baseline(self._saved_baselines)

    def _master_ms_to_host_ts(self, master_ms: int, now: float) -> float:
        """Aligns Master's millisecond clock to monotonic host seconds, handling reboots & 32-bit wrap."""
        if self._last_master_ms_raw is not None:
            diff = master_ms - self._last_master_ms_raw
            if diff < -0x80000000:
                self._master_ms_wrap_offset += 0x100000000
            elif diff < -10000:
                # Master rebooted cleanly -> re-anchor offset
                self._master_ms_wrap_offset = 0
                self._master_clock_offset = None
        self._last_master_ms_raw = master_ms

        master_s = (master_ms + self._master_ms_wrap_offset) / 1000.0
        est_off = now - master_s
        if self._master_clock_offset is None or abs(est_off - self._master_clock_offset) > 2.0:
            self._master_clock_offset = est_off
        else:
            self._master_clock_offset = 0.995 * self._master_clock_offset + 0.005 * est_off
        return master_s + self._master_clock_offset

    # ========================================================================
    # UDP Binary Packet Ingestion
    # ========================================================================
    def ingest_udp(self, data: bytes) -> None:
        if len(data) < 8:
            return
        magic, ver, pkt_type, master_ms = struct.unpack_from(FMT_HEADER, data, 0)
        if magic != PROTO_MAGIC or ver != PROTO_VERSION:
            return

        self.udp_rx_total += 1
        now = time.time()
        master_ts = self._master_ms_to_host_ts(master_ms, now)

        if pkt_type == UDP_CSI_LINK and len(data) >= struct.calcsize(FMT_CSI_PKT):
            fields = struct.unpack_from(FMT_CSI_PKT, data, 0)
            rx_chip = fields[4]
            tx_node = fields[6]
            rx_node = fields[7]
            rssi = float(fields[8])
            noise = float(fields[9])
            seq = fields[10]
            amp_mean = fields[11] / 10.0
            amp_std = fields[12] / 10.0
            phase_jitter = fields[13] / 100.0
            channel = fields[14]
            flags = fields[15]
            reserved = fields[16]
            subs = np.array(fields[17:17 + NUM_SUBCARRIERS], dtype=np.float32)

            v2 = bool(flags & CSI_FLAG_V2_METRICS)
            if v2:
                age_ms = float((reserved & 0xFF) * 2)
                ratio_std = float((reserved >> 8) & 0xFF) / 100.0
                cap_ts = master_ts - (age_ms / 1000.0)
            else:
                ratio_std = 0.0
                cap_ts = master_ts

            self._update_node_seen(rx_node, rx_chip, channel, now, simulated=False)
            if tx_node in (1, 2, 3):
                self._update_node_seen(tx_node, None, channel, now, simulated=False)

            self._process_csi_sample(
                tx_node=tx_node, rx_node=rx_node, rssi=rssi, noise=noise, seq=seq,
                amp_mean=amp_mean, amp_std=amp_std, phase_jitter=phase_jitter,
                channel=channel, subs=subs, now=now, cap_ts=cap_ts,
                ratio_std=ratio_std, v2_metrics=v2,
            )

        elif pkt_type == UDP_BLE_BATCH and len(data) >= struct.calcsize(FMT_BLE_HDR):
            _, _, _, _, observer_node, count = struct.unpack_from(FMT_BLE_HDR, data, 0)
            offset = struct.calcsize(FMT_BLE_HDR)
            item_sz = struct.calcsize(FMT_BLE_ITEM)
            for _ in range(min(count, 8)):
                if offset + item_sz > len(data):
                    break
                raw = struct.unpack_from(FMT_BLE_ITEM, data, offset)
                offset += item_sz
                mac = mac_str(raw[0:6])
                rssi = float(raw[6])
                addr_type = raw[7]
                tx_power = raw[8]
                company_id = raw[10]
                self._process_ble_sighting(observer_node, mac, rssi, addr_type, tx_power, company_id, now)

        elif pkt_type == UDP_NODE_HEART and len(data) >= struct.calcsize(FMT_HEARTBEAT):
            f = struct.unpack_from(FMT_HEARTBEAT, data, 0)
            node_id = f[4]
            chip_code = f[5]
            channel = f[6]
            is_master = bool(f[7])
            sta_rssi = f[8]
            mac = mac_str(f[9:15])
            heap_kb = f[15]
            csi_tot = f[16]
            ble_tot = f[17]
            nr = self.nodes.get(node_id) or NodeRuntime(node_id=node_id)
            nr.chip_type = "ESP32-S3" if chip_code == 1 else ("ESP32-C3" if chip_code == 2 else "ESP32")
            nr.channel = channel
            nr.is_master = is_master
            nr.sta_rssi = sta_rssi
            nr.mac = mac
            nr.free_heap_kb = heap_kb
            nr.csi_rx_total = csi_tot
            nr.ble_seen_total = ble_tot
            nr.last_seen = now
            nr.simulated = False
            self.nodes[node_id] = nr

    def _update_node_seen(self, node_id: int, chip_code: Optional[int], channel: int, now: float, simulated: bool):
        nr = self.nodes.get(node_id)
        if nr is None:
            nr = NodeRuntime(node_id=node_id, is_master=(node_id == 1))
            self.nodes[node_id] = nr
        if chip_code == 1:
            nr.chip_type = "ESP32-S3"
        elif chip_code == 2:
            nr.chip_type = "ESP32-C3"
        if channel > 0:
            nr.channel = channel
        nr.last_seen = now
        nr.simulated = simulated

    # ========================================================================
    # Smart Quiet Calibration ("Auto-Wait") + Persistent Baseline
    # ========================================================================
    def recalibrate(self, smart_wait: bool = True) -> Dict[str, Any]:
        now = time.time()
        if not smart_wait:
            self._begin_baseline_capture(now)
            return {"ok": True, "state": self.cal_state}

        self.cal_state = "waiting_quiet"
        self.cal_started_at = now
        self.cal_quiet_since = 0.0
        self.cal_message = "Waiting for room stillness (no motion or microwave)..."
        return {"ok": True, "state": self.cal_state}

    def _begin_baseline_capture(self, now: float) -> None:
        self.cal_state = "capturing"
        self.cal_started_at = now
        self.cal_message = "Capturing clean empty-room baseline..."
        for link in self.links.values():
            link.empty_baseline = None
            link.dynamic_baseline = None
            link.empty_rssi = None
            link.empty_ratio_std = 0.0
            link.calibrating_samples.clear()
            link.calibrating_rssi.clear()
            link.calibrating_ratio.clear()
            link.hampel_sub_win.clear()
            link.hampel_rssi_win.clear()
            link.delta_hist.clear()
            link.ts_hist.clear()
            link.sub_hist.clear()
            link.dyn_hist.clear()
            link.static_shift = 0.0
            link.static_smooth = 0.0
            link.dynamic_delta = 0.0
            link.dynamic_smooth = 0.0
            link.delta = 0.0
            link.delta_smooth = 0.0
            link.breath_rpm = 0.0
            link.raw_breath_rpm = 0.0
            link.breath_snr = 0.0
            link.classification = "EMPTY"
        self.tracks.clear()
        self.motion_history.clear()
        self._baseline_dirty = True

    def _tick_calibration(self, now: float) -> None:
        if self.cal_state == "waiting_quiet":
            active = [l for l in self.links.values() if now - l.last_ts < 4.0]
            calm = (not self.rf_interference) and (
                not active or sum(1 for l in active if l.dynamic_smooth > 1.2) <= max(0, len(active) // 4)
            )
            if calm:
                if self.cal_quiet_since == 0.0:
                    self.cal_quiet_since = now
                if now - self.cal_quiet_since >= 1.2:
                    self._begin_baseline_capture(now)
            else:
                self.cal_quiet_since = 0.0
                if self.rf_interference:
                    self.cal_message = "RF / microwave interference active; waiting for calm..."
                else:
                    self.cal_message = "Motion detected in room; waiting 1.5 s for stillness..."
                if now - self.cal_started_at > 10.0:
                    self._begin_baseline_capture(now)

        elif self.cal_state == "capturing":
            active = [l for l in self.links.values() if now - l.last_ts < 4.0]
            if active and all(l.empty_baseline is not None for l in active):
                self._persist_baselines()
                self._baseline_dirty = False
                self.cal_state = "done"
                self.cal_message = "Calibration saved to disk (persistent)."
            elif now - self.cal_started_at > 6.0:
                self._persist_baselines()
                self._baseline_dirty = False
                self.cal_state = "done"
                self.cal_message = "Calibration completed and saved."

    # ========================================================================
    # Upgraded Per-Link DSP: Hampel + 1/sigma^2 Weights + RSSI Shadow + PCA + Lomb-Scargle
    # ========================================================================
    @staticmethod
    def _default_weights_from_baseline(arr: np.ndarray) -> np.ndarray:
        active = arr > 0.5
        if not np.any(active):
            return np.full(NUM_SUBCARRIERS, 1.0 / NUM_SUBCARRIERS, dtype=np.float32)
        w = np.where(active, 1.0, 0.0).astype(np.float32)
        return w / float(np.sum(w))

    def _process_csi_sample(
        self,
        tx_node: int,
        rx_node: int,
        rssi: float,
        noise: float,
        seq: int,
        amp_mean: float,
        amp_std: float,
        phase_jitter: float,
        channel: int,
        subs: np.ndarray,
        now: float,
        cap_ts: Optional[float] = None,
        ratio_std: float = 0.0,
        v2_metrics: bool = False,
    ) -> None:
        key = f"{tx_node}->{rx_node}"
        link = self.links.get(key)
        if link is None:
            link = LinkState(key=key, tx_node=tx_node, rx_node=rx_node)
            saved = self._saved_baselines.get(key)
            if saved and len(saved.get("empty", [])) == NUM_SUBCARRIERS and self.cal_state != "capturing":
                arr = np.array(saved["empty"], dtype=np.float32)
                link.empty_baseline = arr.copy()
                link.dynamic_baseline = arr.copy()
                link.noise_floor_static = float(saved.get("nf_static", 0.8))
                link.noise_floor_dyn = float(saved.get("nf_dyn", 0.7))
                if saved.get("weights") and len(saved["weights"]) == NUM_SUBCARRIERS:
                    w = np.maximum(0.0, np.array(saved["weights"], dtype=np.float32))
                    sw = float(np.sum(w))
                    link.sub_weights = (w / sw) if sw > 1e-6 else self._default_weights_from_baseline(arr)
                else:
                    link.sub_weights = self._default_weights_from_baseline(arr)
                if saved.get("empty_rssi") is not None:
                    link.empty_rssi = float(saved["empty_rssi"])
                link.rssi_nf = float(saved.get("rssi_nf", 1.5))
                link.empty_ratio_std = float(saved.get("empty_ratio_std", 0.0))
            self.links[key] = link

        # Enforce strictly increasing capture timestamp per link for spectral algorithms
        t_cap = float(cap_ts) if cap_ts is not None else now
        if link.last_cap_ts > 0.0 and t_cap <= link.last_cap_ts:
            t_cap = link.last_cap_ts + 0.001
        link.last_cap_ts = t_cap

        # 1) Hampel outlier filter (7-sample rolling median + 3*MAD) rejects impulsive spikes
        link.hampel_sub_win.append(subs.copy())
        link.hampel_rssi_win.append(rssi)
        if len(link.hampel_sub_win) >= 5:
            win_s = np.stack(link.hampel_sub_win)
            med_s = np.median(win_s, axis=0)
            mad_s = np.median(np.abs(win_s - med_s), axis=0) * 1.4826 + 0.60
            subs_clean = np.where(np.abs(subs - med_s) > 3.0 * mad_s, med_s, subs).astype(np.float32)

            win_r = np.array(link.hampel_rssi_win, dtype=np.float32)
            med_r = float(np.median(win_r))
            mad_r = float(np.median(np.abs(win_r - med_r))) * 1.4826 + 1.0
            rssi_clean = med_r if abs(rssi - med_r) > 3.0 * mad_r else rssi
        else:
            subs_clean = subs
            rssi_clean = rssi

        link.rssi = 0.7 * link.rssi + 0.3 * rssi_clean if link.pkt_count > 0 else rssi_clean
        link.noise_floor = noise
        link.multipath_spread = 0.7 * link.multipath_spread + 0.3 * amp_std if link.pkt_count > 0 else amp_std
        link.phase_jitter = phase_jitter
        link.ratio_std = ratio_std
        link.v2_metrics = v2_metrics
        link.channel = channel
        link.seq = seq
        link.pkt_count += 1
        link.last_ts = now
        link.last_amp = subs_clean

        # Normalize only over active non-zero subcarriers so legacy zero-guard links don't distort scale
        active_now = subs_clean > 0.5
        if np.any(active_now):
            mean_val = float(np.mean(subs_clean[active_now])) + 1e-3
        else:
            mean_val = float(np.mean(subs_clean)) + 1e-3
        norm_subs = subs_clean * (25.0 / mean_val)

        # 2) Empty-room baseline calibration with per-subcarrier 1/sigma_k^2 stability weights
        if link.empty_baseline is None:
            link.calibrating_samples.append(norm_subs)
            link.calibrating_rssi.append(rssi_clean)
            if v2_metrics:
                link.calibrating_ratio.append(ratio_std)
            if len(link.calibrating_samples) >= 28:
                stack = np.stack(link.calibrating_samples)
                med = np.median(stack, axis=0).astype(np.float32)
                link.empty_baseline = med.copy()
                link.dynamic_baseline = med.copy()

                # Stability weights: zero-out dead guard subcarriers, down-weight high-variance edges
                active_mask = med > 0.5
                var_k = np.var(stack, axis=0).astype(np.float32)
                raw_w = np.where(active_mask, 1.0 / (var_k + 0.35), 0.0).astype(np.float32)
                sw = float(np.sum(raw_w))
                link.sub_weights = (raw_w / sw) if sw > 1e-6 else self._default_weights_from_baseline(med)

                diffs = stack - med
                rms_per_frame = np.sqrt(np.sum((diffs * diffs) * link.sub_weights[None, :], axis=1))
                frame_to_frame = np.diff(stack, axis=0)
                dyn_per_frame = np.sqrt(np.sum((frame_to_frame * frame_to_frame) * link.sub_weights[None, :], axis=1))

                cap = 1.25 if link.rssi > -68.0 else (1.85 if link.rssi > -78.0 else 2.40)
                link.noise_floor_static = float(min(cap, max(0.45, np.percentile(rms_per_frame, 55))))
                link.noise_floor_dyn = float(min(cap, max(0.40, np.percentile(dyn_per_frame, 55))))

                rssi_arr = np.array(link.calibrating_rssi, dtype=np.float32)
                link.empty_rssi = float(np.median(rssi_arr))
                link.rssi_nf = float(np.clip(np.percentile(np.abs(rssi_arr - link.empty_rssi), 70), 0.8, 3.0))
                link.empty_ratio_std = float(np.median(link.calibrating_ratio)) if link.calibrating_ratio else 0.0

                link.calibrating_samples.clear()
                link.calibrating_rssi.clear()
                link.calibrating_ratio.clear()
                if not self._saved_baselines.get(key):
                    self._baseline_dirty = True
            return

        # 3) Weighted subcarrier deviation + Calibrated RSSI shadowing + v2 Quadrature CSI-Ratio
        w_sub = link.sub_weights
        diff_static = norm_subs - link.empty_baseline
        raw_static_rms = float(np.sqrt(np.sum((diff_static * diff_static) * w_sub)))
        static_sub_rms = max(0.0, raw_static_rms - link.noise_floor_static * 0.75)

        # Recover common-mode LOS shadowing erased by mean normalization (bounded & noise-gated)
        shadow_boost = 0.0
        if link.empty_rssi is not None and link.rssi > -82.0:
            rssi_dev = max(0.0, abs(link.rssi - link.empty_rssi) - link.rssi_nf * 1.15)
            shadow_boost = min(2.2, 0.20 * rssi_dev)

        # v2 Single-Antenna CSI Subcarrier Ratio quadrature channel (breaks amplitude Fresnel blind spots)
        ratio_delta = 0.0
        if v2_metrics and link.empty_ratio_std >= 0.0:
            ratio_delta = min(1.5, max(0.0, abs(ratio_std - link.empty_ratio_std) - 0.07) * 2.2)

        static_rms = static_sub_rms + shadow_boost + 0.45 * ratio_delta

        diff_dyn = norm_subs - link.dynamic_baseline
        raw_dyn_rms = float(np.sqrt(np.sum((diff_dyn * diff_dyn) * w_sub)))
        link.dynamic_baseline = 0.93 * link.dynamic_baseline + 0.07 * norm_subs
        dyn_rms = max(0.0, raw_dyn_rms - link.noise_floor_dyn * 0.75)

        thresh = float(self.store["settings"].get("motion_threshold", 1.8))
        if not self.rf_interference:
            if static_rms < thresh * 0.35 and dyn_rms < thresh * 0.25:
                link.empty_baseline = 0.996 * link.empty_baseline + 0.004 * norm_subs
                link.noise_floor_dyn = 0.995 * link.noise_floor_dyn + 0.005 * max(0.4, raw_dyn_rms)
                if link.empty_rssi is not None:
                    link.empty_rssi = 0.996 * link.empty_rssi + 0.004 * rssi_clean
                if v2_metrics:
                    link.empty_ratio_std = 0.995 * link.empty_ratio_std + 0.005 * ratio_std
                link.still_no_breath_since = 0.0
            elif (
                (link.dynamic_smooth < 0.38 and link.breath_energy < 0.16 and link.static_smooth > 0.65)
                or (
                    link.static_smooth > 3.5
                    and link.dynamic_smooth < 0.50
                    and (link.dynamic_smooth / (link.static_smooth + 1e-3)) < 0.075
                )
            ):
                req_s = 25.0 if link.static_smooth > 3.5 and link.breath_energy >= 0.16 else 18.0
                if link.still_no_breath_since == 0.0:
                    link.still_no_breath_since = now
                elif now - link.still_no_breath_since >= req_s:
                    link.empty_baseline = 0.980 * link.empty_baseline + 0.020 * norm_subs
                    if link.empty_rssi is not None:
                        link.empty_rssi = 0.985 * link.empty_rssi + 0.015 * rssi_clean
            else:
                link.still_no_breath_since = 0.0

        link.static_shift = static_rms
        link.static_smooth = 0.80 * link.static_smooth + 0.20 * static_rms

        pj_gate = 0.45 if v2_metrics else 0.60
        phase_weight = 0.20 if link.rssi > -68.0 else 0.05
        dyn_combined = dyn_rms + phase_weight * max(0.0, phase_jitter - pj_gate) + 0.35 * ratio_delta
        link.dynamic_delta = dyn_combined
        link.dynamic_smooth = 0.45 * link.dynamic_smooth + 0.55 * dyn_combined
        link.recent_din_peak = max(link.dynamic_smooth, link.recent_din_peak * 0.955)

        link.delta = max(dyn_combined, static_rms * 0.85)
        link.delta_smooth = max(link.dynamic_smooth, link.static_smooth * 0.85)

        link.delta_hist.append(link.delta)
        link.dyn_hist.append(link.dynamic_smooth)
        link.sub_hist.append(diff_static.astype(np.float32))
        link.ts_hist.append(t_cap)

        if len(link.ts_hist) >= 40 and (link.pkt_count % 5 == 0):
            self._run_spectral_classifier(link)
        else:
            self._classify_link(link)

    @staticmethod
    def _autocorr_at_period(sig: np.ndarray, ts: np.ndarray, period_s: float) -> float:
        """Normalized autocorrelation at lag = period_s (separates rhythmic breathing from 1/f drift)."""
        span = float(ts[-1] - ts[0])
        if period_s <= 0.5 or span < period_s * 1.6 or len(ts) < 24:
            return 0.0
        n_uni = max(40, min(220, int(span * 10.0)))
        t_uni = np.linspace(ts[0], ts[-1], n_uni)
        dt = float(t_uni[1] - t_uni[0])
        lag = int(round(period_s / dt))
        if lag < 2 or lag >= n_uni - 6:
            return 0.0
        y = np.interp(t_uni, ts, sig)
        y = y - np.mean(y)
        denom = float(np.dot(y, y))
        if denom < 1e-8:
            return 0.0
        a = y[:-lag]
        b = y[lag:]
        na = float(np.sqrt(np.dot(a, a)))
        nb = float(np.sqrt(np.dot(b, b)))
        if na < 1e-8 or nb < 1e-8:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def _run_spectral_classifier(self, link: LinkState) -> None:
        ts = np.array(link.ts_hist, dtype=np.float64)
        span = float(ts[-1] - ts[0])
        if span < 2.5:
            self._classify_link(link)
            return
        fs = (len(ts) - 1) / span
        link.fs_hz = float(fs)
        if fs < 3.5:
            self._classify_link(link)
            return

        # 1) Build stability-weighted subcarrier matrix over active subcarriers (up to 20s window!)
        t_cut = ts[-1] - min(span, 20.0)
        start_i = int(np.searchsorted(ts, t_cut))
        ts_w = ts[start_i:]
        if len(ts_w) < 30:
            self._classify_link(link)
            return
        t0 = ts_w[0]
        t_rel = ts_w - t0
        span_w = float(t_rel[-1])

        active_idx = np.where(link.sub_weights > 1e-5)[0]
        if len(active_idx) < 4:
            active_idx = np.arange(NUM_SUBCARRIERS)

        X_raw = np.stack(list(link.sub_hist)[start_i:])[:, active_idx].astype(np.float64)
        w_sqrt = np.sqrt(link.sub_weights[active_idx].astype(np.float64))
        X = X_raw * w_sqrt[None, :] * math.sqrt(len(active_idx))

        # Linear detrend each subcarrier column vs capture time -> removes 1/f drift piling on 13 RPM!
        t_c = t_rel - np.mean(t_rel)
        t_var = float(np.dot(t_c, t_c)) + 1e-9
        X_mean = np.mean(X, axis=0, keepdims=True)
        X_c = X - X_mean
        slopes = (t_c @ X_c) / t_var
        X_dt = X_c - np.outer(t_c, slopes)

        # Inter-subcarrier spatial correlation over recent ~1.5s (human Fresnel vs broadband RF noise)
        n_recent = min(len(X_dt), 36)
        if n_recent >= 12 and X_dt.shape[1] >= 4:
            xr = X_dt[-n_recent:]
            norms = np.linalg.norm(xr, axis=0) + 1e-8
            xn = xr / norms[None, :]
            adj_dots = np.abs(np.sum(xn[:, :-1] * xn[:, 1:], axis=0))
            link.sub_corr = float(np.mean(adj_dots))
        else:
            link.sub_corr = 0.0

        # 2) Fast PCA (32x32 covariance eigendecomposition) aligns opposite-phase subcarriers constructively
        cov = (X_dt.T @ X_dt) / max(1, len(X_dt) - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        pc1 = X_dt @ eigvecs[:, -1]
        pc2 = X_dt @ eigvecs[:, -2] if X_dt.shape[1] >= 2 else pc1

        # Normalize PC variance back to per-subcarrier amplitude scale for consistent thresholds
        inv_scale = 1.0 / math.sqrt(max(1, len(active_idx)))
        pc1 = pc1 * inv_scale
        pc2 = pc2 * inv_scale

        # 3) Lomb-Scargle periodogram on irregular capture timestamps (0.30 RPM grid, zero interpolation artifacts!)
        # Breathing band (0.15..0.55 Hz) on long window (up to 20s)
        best_b_snr = 0.0
        best_b_rms = 0.0
        best_b_peak = 0.0
        best_b_freq = 0.0
        best_b_spec = None
        best_b_pc = pc1

        t_len = float(len(t_rel))
        for pc_cand in (pc1, pc2):
            if float(np.std(pc_cand)) < 1e-6:
                continue
            pg_b = lombscargle(t_rel, pc_cand, _BREATH_ANG_FREQS, precenter=True, normalize=False)
            amp_b = np.sqrt(np.maximum(0.0, 4.0 * pg_b / t_len))
            med_b = float(np.median(amp_b)) + 1e-4
            idx_b = int(np.argmax(amp_b))
            pk_b = float(amp_b[idx_b])
            snr_b = pk_b / med_b
            if snr_b > best_b_snr:
                best_b_snr = snr_b
                best_b_rms = float(np.sqrt(np.mean(amp_b * amp_b)))
                best_b_peak = pk_b
                best_b_freq = float(_BREATH_FREQS[idx_b])
                best_b_spec = amp_b
                best_b_pc = pc_cand

        if best_b_spec is None:
            best_b_spec = np.zeros_like(_BREATH_FREQS)

        # Validate rhythmic breathing via autocorrelation at lag = 1 / f_peak
        acorr = self._autocorr_at_period(best_b_pc, t_rel, 1.0 / best_b_freq) if best_b_freq > 0.1 else 0.0
        link.breath_energy = best_b_rms
        link.breath_snr = round(best_b_snr, 2)
        link.breath_acorr = round(acorr, 2)

        # Strict quality gate for raw RPM (also gated by PERSON_STILL state in _classify_link!)
        if span_w >= 7.5 and best_b_peak >= 0.14 and best_b_snr >= 2.8 and acorr >= 0.22:
            link.raw_breath_rpm = best_b_freq * 60.0
        else:
            link.raw_breath_rpm = 0.0

        # 4) Walking / Fast / Fan bands on snappy recent <=8s slice of PC1
        t_mot_cut = t_rel[-1] - min(span_w, 8.0)
        m_i = int(np.searchsorted(t_rel, t_mot_cut))
        t_m = t_rel[m_i:]
        pc1_m = pc1[m_i:]
        if len(t_m) >= 24 and float(np.std(pc1_m)) >= 1e-6:
            pg_m = lombscargle(t_m, pc1_m, _MOTION_ANG_FREQS, precenter=True, normalize=False)
            amp_m = np.sqrt(np.maximum(0.0, 4.0 * pg_m / float(len(t_m))))
        else:
            amp_m = np.zeros_like(_MOTION_FREQS)

        w_mask = (_MOTION_FREQS >= 0.75) & (_MOTION_FREQS <= 2.50)
        f_mask = (_MOTION_FREQS >= 2.60) & (_MOTION_FREQS <= 6.50)
        w_vals = amp_m[w_mask]
        f_vals = amp_m[f_mask]
        link.walk_energy = float(np.sqrt(np.mean(w_vals * w_vals))) if len(w_vals) else 0.0
        link.fast_energy = float(np.sqrt(np.mean(f_vals * f_vals))) if len(f_vals) else 0.0
        f_peak = float(np.max(f_vals)) if len(f_vals) else 0.0
        median_fast = float(np.median(f_vals) + 1e-4) if len(f_vals) else 1.0
        link.fan_score = f_peak / median_fast

        # Combined UI spectrum (0.15..6.5 Hz)
        ui_f = np.concatenate([_BREATH_FREQS[::4], _MOTION_FREQS[::2]])
        ui_m = np.concatenate([best_b_spec[::4], amp_m[::2]])
        link.spectrum_freqs = [round(float(f), 2) for f in ui_f]
        link.spectrum_mags = [round(float(m), 3) for m in ui_m]

        self._classify_link(link)

    def _classify_link(self, link: LinkState) -> None:
        thresh = float(self.store["settings"].get("motion_threshold", 1.8))
        b_thresh = float(self.store["settings"].get("breath_threshold", 0.40)) * 0.38
        pet_sens = float(self.store["settings"].get("pet_sensitivity", 1.0))

        # Default: suppress breath_rpm unless state is confirmed PERSON_STILL
        link.breath_rpm = 0.0

        if link.fan_score > 11.5 and link.walk_energy < b_thresh * 1.4 and link.static_smooth < thresh * 0.9:
            link.classification = "FAN_NOISE"
            return

        if link.static_smooth >= 1.5:
            move_din_req = min(2.35, max(thresh * 1.0, 0.14 * link.static_smooth + 1.30))
            if (
                link.dynamic_smooth >= move_din_req
                or (
                    link.dynamic_smooth >= 1.55
                    and link.walk_energy >= 0.36
                    and (link.dynamic_smooth / (link.static_smooth + 1.0)) >= 0.25
                )
            ):
                link.classification = "PERSON_MOVING"
                return
        else:
            if (
                link.dynamic_smooth >= thresh * 0.80
                or (
                    link.walk_energy >= max(0.24, b_thresh * 1.6)
                    and max(link.dynamic_smooth, link.recent_din_peak * 0.85) >= thresh * 0.58
                )
            ):
                link.classification = "PERSON_MOVING"
                return

        if (
            link.static_smooth >= max(0.95, thresh * 0.60)
            or (
                link.breath_energy >= max(0.22, b_thresh * 1.30)
                and link.breath_snr >= 2.8
                and link.static_smooth >= 0.40
                and link.breath_energy > link.fast_energy * 1.35
                and link.rssi > -74.0
            )
        ):
            link.classification = "PERSON_STILL"
            link.breath_rpm = link.raw_breath_rpm
            return

        link.classification = "EMPTY"

    # ========================================================================
    # BLE Tracking & Multi-Node Trilateration
    # ========================================================================
    def _process_ble_sighting(
        self,
        observer_node: int,
        mac: str,
        rssi: float,
        addr_type: int,
        tx_power: int,
        company_id: int,
        now: float,
    ) -> None:
        dev = self.ble_devices.get(mac)
        if dev is None:
            dev = BleDeviceRuntime(
                mac=mac,
                vendor=BLE_VENDORS.get(company_id, f"0x{company_id:04X}" if company_id else "Generic"),
                addr_type=addr_type,
            )
            self.ble_devices[mac] = dev
        if tx_power != -127 and -100 <= tx_power <= 10:
            dev.tx_power = tx_power
        if company_id in BLE_VENDORS:
            dev.vendor = BLE_VENDORS[company_id]

        prev = dev.rssi_by_node.get(observer_node)
        dev.rssi_by_node[observer_node] = rssi if prev is None else (0.65 * prev + 0.35 * rssi)
        dev.ts_by_node[observer_node] = now
        if now - dev.last_seen >= 0.8 or not dev.rssi_hist:
            dev.rssi_hist.append(max(dev.rssi_by_node.values()))
        dev.last_seen = now

    # ========================================================================
    # Wall-Aware Grid Cache + Woodbury Tikhonov RTI Precomputation
    # ========================================================================
    def _ensure_grid_cache(self) -> Tuple[np.ndarray, np.ndarray]:
        rw = float(self.store["room"]["width_m"])
        rh = float(self.store["room"]["height_m"])
        nodes_cfg = self.store["nodes"]
        walls = self.store.get("walls", [])
        att_pts = self.store.get("attenuation_points", [])

        key = (
            rw,
            rh,
            tuple(
                (str(nid), round(float(nodes_cfg[str(nid)]["x"]), 3), round(float(nodes_cfg[str(nid)]["y"]), 3))
                for nid in (0, 1, 2, 3)
                if str(nid) in nodes_cfg
            ),
            tuple(
                (round(float(w["x1"]), 2), round(float(w["y1"]), 2), round(float(w["x2"]), 2), round(float(w["y2"]), 2))
                for w in walls
            ),
            len(att_pts),
        )
        if key == self._grid_cache_key and self._gx is not None and self._gy is not None:
            return self._gx, self._gy

        xs = np.linspace(0.0, rw, GRID_W, dtype=np.float32)
        ys = np.linspace(0.0, rh, GRID_H, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        self._gx, self._gy = gx, gy

        bxs = np.linspace(0.4, max(0.8, rw - 0.4), 24, dtype=np.float32)
        bys = np.linspace(0.4, max(0.8, rh - 0.4), 18, dtype=np.float32)
        self._ble_gx, self._ble_gy = np.meshgrid(bxs, bys)

        self._edge_w_cache.clear()
        self._edge_geom_cache.clear()
        self._edge_base_rn.clear()

        px_flat = gx.ravel().astype(np.float32)
        py_flat = gy.ravel().astype(np.float32)
        n_pix = len(px_flat)

        # Build Wall-Aware spatial covariance C_x (1200x1200) for Woodbury Tikhonov RTI
        dx_mat = px_flat[:, None] - px_flat[None, :]
        dy_mat = py_flat[:, None] - py_flat[None, :]
        dist_mat = np.sqrt(dx_mat * dx_mat + dy_mat * dy_mat)
        delta_c = 0.78  # Human-scale spatial correlation radius (m)
        C_x = np.exp(-dist_mat / delta_c).astype(np.float32)

        # Attenuate spatial correlation across drawn walls so energy doesn't bleed across rooms
        # Only consider interior walls (skip exact room-perimeter borders to save cycles)
        for w in walls:
            wx1, wy1, wx2, wy2 = float(w["x1"]), float(w["y1"]), float(w["x2"]), float(w["y2"])
            wlen = math.hypot(wx2 - wx1, wy2 - wy1)
            if wlen < 0.25:
                continue
            # Vectorized segment straddle test: side of wall line
            o_wall = (wx2 - wx1) * (py_flat - wy1) - (wy2 - wy1) * (px_flat - wx1)
            opp_side = (o_wall[:, None] * o_wall[None, :]) < -1e-6
            if not np.any(opp_side):
                continue
            # Only test pairs within 2.5m (beyond that exp(-d/delta_c) is already tiny)
            cand = opp_side & (dist_mat < 2.6)
            ri, ci = np.where(cand)
            if len(ri) == 0:
                continue
            ax, ay = px_flat[ri], py_flat[ri]
            bx, by = px_flat[ci], py_flat[ci]
            o3 = (bx - ax) * (wy1 - ay) - (by - ay) * (wx1 - ax)
            o4 = (bx - ax) * (wy2 - ay) - (by - ay) * (wx2 - ax)
            hit = (o3 * o4) < -1e-6
            if np.any(hit):
                C_x[ri[hit], ci[hit]] *= 0.18

        W_rows = []
        tikh_pairs: List[Tuple[int, int]] = []
        for a, b in CANONICAL_EDGES:
            p1, p2 = nodes_cfg.get(str(a)), nodes_cfg.get(str(b))
            if not p1 or not p2:
                continue
            x1, y1 = float(p1["x"]), float(p1["y"])
            x2, y2 = float(p2["x"]), float(p2["y"])
            llen = math.hypot(x2 - x1, y2 - y1)
            if llen < 0.2:
                continue

            # Wall- & Attenuation-Aware Fresnel width & noise variance prior
            n_walls = _count_walls_crossed(x1, y1, x2, y2, walls)
            excess_db_near = 0.0
            if att_pts:
                near_vals = []
                for pt in att_pts:
                    d_ex = max(0.0, math.hypot(float(pt["x"]) - x1, float(pt["y"]) - y1)
                               + math.hypot(float(pt["x"]) - x2, float(pt["y"]) - y2) - llen)
                    if d_ex < 0.8:
                        near_vals.append(float(pt.get("excess_db", 0.0)))
                if near_vals:
                    excess_db_near = float(np.mean(near_vals))

            sigma = max(0.32, min(0.95, 0.14 * llen + 0.06 * n_walls + 0.01 * min(15.0, excess_db_near)))
            d1 = np.sqrt((gx - x1) ** 2 + (gy - y1) ** 2)
            d2 = np.sqrt((gx - x2) ** 2 + (gy - y2) ** 2)
            excess = np.maximum(0.0, (d1 + d2) - llen)
            w_grid = np.exp(-excess / sigma).astype(np.float32)

            self._edge_w_cache[(a, b)] = w_grid
            self._edge_geom_cache[(a, b)] = (x1, y1, x2, y2, llen, sigma)
            self._edge_base_rn[(a, b)] = 1.0 + 0.35 * n_walls + 0.03 * min(15.0, excess_db_near)

            # C_x-norm normalization: makes G = W C_x W^T a dimensionless correlation matrix (diag == 1.0)
            # so alpha is scale-invariant across any room size and peak(x_hat) matches unit edge energy ~1.0!
            w_flat = w_grid.ravel().astype(np.float32)
            cw = C_x @ w_flat
            cx_norm = float(math.sqrt(max(1e-6, float(np.dot(w_flat, cw)))))
            w_norm = w_flat / cx_norm
            W_rows.append(w_norm)
            tikh_pairs.append((a, b))

        if W_rows:
            W_mat = np.stack(W_rows, axis=0).astype(np.float32)  # (M, 1200)
            B_raw = (C_x @ W_mat.T).astype(np.float32)           # (1200, M)
            G_raw = (W_mat @ B_raw).astype(np.float32)           # (M, M), diag == 1.0
            # Calibrate B so an isolated unit edge y=1 with alpha=0.55 peaks at ~1.0 (matching m_cov scale)
            col_peaks = np.max(B_raw, axis=0)
            mean_peak = float(np.mean(col_peaks)) if len(col_peaks) else 1.0
            gain = 1.55 / max(0.25, mean_peak)
            self._tikh_B = (B_raw * gain).astype(np.float32)
            self._tikh_G = G_raw
            self._tikh_pairs = tikh_pairs
        else:
            self._tikh_B = None
            self._tikh_G = None
            self._tikh_pairs = []

        self._grid_cache_key = key
        return gx, gy

    def _solve_tikhonov_field(
        self,
        edge_vals: Dict[Tuple[int, int], float],
        edge_rn: Dict[Tuple[int, int], float],
        alpha: float = 0.55,
    ) -> np.ndarray:
        """Woodbury dual Tikhonov / VRTI reconstruction (M<=6 -> microsecond 6x6 solve)."""
        if self._tikh_B is None or self._tikh_G is None or not self._tikh_pairs:
            return np.zeros((GRID_H, GRID_W), dtype=np.float32)

        act_idx = []
        y_vec = []
        rn_vec = []
        for idx, pair in enumerate(self._tikh_pairs):
            if pair in edge_vals:
                act_idx.append(idx)
                y_vec.append(float(edge_vals[pair]))
                rn_vec.append(float(edge_rn.get(pair, 1.0)))

        if not act_idx:
            return np.zeros((GRID_H, GRID_W), dtype=np.float32)

        y = np.array(y_vec, dtype=np.float64)
        if float(np.max(y)) < 1e-4:
            return np.zeros((GRID_H, GRID_W), dtype=np.float32)

        G_sub = self._tikh_G[np.ix_(act_idx, act_idx)].astype(np.float64)
        R_diag = np.diag(np.array(rn_vec, dtype=np.float64) * alpha)
        B_sub = self._tikh_B[:, act_idx].astype(np.float64)
        try:
            dual_w = np.linalg.solve(G_sub + R_diag, y)
            x_hat = B_sub @ dual_w
        except np.linalg.LinAlgError:
            x_hat = B_sub @ (y / (np.diag(G_sub) + alpha))

        return np.maximum(0.0, x_hat).reshape((GRID_H, GRID_W)).astype(np.float32)

    def _update_ble_positions(self, now: float) -> None:
        stale = [m for m, d in self.ble_devices.items() if now - d.last_seen > 16.0]
        for m in stale:
            del self.ble_devices[m]

        self._ensure_grid_cache()
        tx_ref = float(self.store["settings"].get("ble_tx_ref", -58.0))
        path_n = float(self.store["settings"].get("ble_path_n", 2.4))
        nodes_cfg = self.store["nodes"]
        rw = float(self.store["room"]["width_m"])
        rh = float(self.store["room"]["height_m"])
        bgx, bgy = self._ble_gx, self._ble_gy

        for dev in self.ble_devices.values():
            obs = []
            for nid, rssi in list(dev.rssi_by_node.items()):
                if now - dev.ts_by_node.get(nid, 0.0) > 14.0:
                    del dev.rssi_by_node[nid]
                    dev.ts_by_node.pop(nid, None)
                    continue
                if rssi < -86.0:
                    continue
                nc = nodes_cfg.get(str(nid))
                if not nc:
                    continue
                dist = 10.0 ** ((tx_ref - rssi) / (10.0 * path_n))
                dist = max(0.35, min(9.0, dist))
                obs.append((float(nc["x"]), float(nc["y"]), dist, rssi))

            if not obs:
                dev.est_x = dev.est_y = dev.est_dist_m = None
                continue

            obs.sort(key=lambda t: t[2])
            dev.est_dist_m = round(obs[0][2], 2)

            if len(obs) == 1:
                nx, ny, dist, _ = obs[0]
                cx, cy = rw / 2.0, rh / 2.0
                ang = math.atan2(cy - ny, cx - nx)
                r = min(dist, 2.2)
                raw_x = max(0.3, min(rw - 0.3, nx + math.cos(ang) * r))
                raw_y = max(0.3, min(rh - 0.3, ny + math.sin(ang) * r))
            else:
                err = np.zeros_like(bgx)
                sx, sy, _, _ = obs[0]
                err += 0.06 * ((bgx - sx) ** 2 + (bgy - sy) ** 2)
                for nx, ny, dist, _ in obs:
                    w = 1.0 / (dist * dist + 0.6)
                    d_grid = np.sqrt((bgx - nx) ** 2 + (bgy - ny) ** 2)
                    err += w * (d_grid - dist) ** 2
                idx = np.unravel_index(int(np.argmin(err)), err.shape)
                raw_x = float(bgx[idx])
                raw_y = float(bgy[idx])

            if dev.est_x is None or dev.est_y is None:
                dev.est_x = round(raw_x, 2)
                dev.est_y = round(raw_y, 2)
            else:
                dev.est_x = round(0.65 * dev.est_x + 0.35 * raw_x, 2)
                dev.est_y = round(0.65 * dev.est_y + 0.35 * raw_y, 2)

    # ========================================================================
    # Vectorized 2D Local-Maxima Peak Extractor (NMS + Weighted Local Centroid)
    # ========================================================================
    def _extract_peaks(
        self,
        grid: np.ndarray,
        gx: np.ndarray,
        gy: np.ndarray,
        min_val: float,
        min_sep_m: float = 2.4,
        max_peaks: int = 4,
    ) -> List[Tuple[float, float, float, int, int]]:
        padded = np.pad(grid, 1, mode="constant", constant_values=-1.0)
        is_max = (
            (grid >= min_val)
            & (grid >= padded[0:-2, 0:-2]) & (grid >= padded[0:-2, 1:-1]) & (grid >= padded[0:-2, 2:])
            & (grid >= padded[1:-1, 0:-2]) & (grid >= padded[1:-1, 2:])
            & (grid >= padded[2:,   0:-2]) & (grid >= padded[2:,   1:-1]) & (grid >= padded[2:,   2:])
        )
        rs, cs = np.where(is_max)
        if len(rs) == 0:
            return []

        order = np.argsort(grid[rs, cs])[::-1]
        filtered: List[Tuple[float, float, float, int, int]] = []
        for idx in order:
            r, c = int(rs[idx]), int(cs[idx])
            v = float(grid[r, c])
            r0, r1 = max(0, r - 2), min(GRID_H, r + 3)
            c0, c1 = max(0, c - 2), min(GRID_W, c + 3)
            sub = grid[r0:r1, c0:c1]
            m = sub >= (v * 0.82)
            w = np.power(sub[m] / (v + 1e-6), 4.0)
            s = float(np.sum(w)) + 1e-6
            px = float(np.sum(gx[r0:r1, c0:c1][m] * w) / s)
            py = float(np.sum(gy[r0:r1, c0:c1][m] * w) / s)
            if all(math.hypot(px - fx, py - fy) >= min_sep_m for fx, fy, _, _, _ in filtered):
                filtered.append((px, py, v, r, c))
                if len(filtered) >= max_peaks:
                    break
        return filtered

    # ========================================================================
    # Wall-Aware Tikhonov/VRTI + CLEAN + 4x4 Kalman + Hungarian + Active ML/BLE Fusion
    # ========================================================================
    def _compute_rti_and_fusion(self, now: float) -> None:
        rw = float(self.store["room"]["width_m"])
        rh = float(self.store["room"]["height_m"])
        nodes_cfg = self.store["nodes"]
        walls = self.store.get("walls", [])
        thresh = float(self.store["settings"].get("motion_threshold", 1.8))
        pet_sens = float(self.store["settings"].get("pet_sensitivity", 1.0))

        gx, gy = self._ensure_grid_cache()

        active_links: List[LinkState] = [
            l for l in self.links.values() if (now - l.last_ts) < 5.0 and l.empty_baseline is not None
        ]

        # 1) SNR-weighted undirected edge fusion across all up-to-6 edges (9 directed links)
        edge_groups: Dict[Tuple[int, int], List[LinkState]] = {}
        for l in active_links:
            pair = (min(l.tx_node, l.rx_node), max(l.tx_node, l.rx_node))
            edge_groups.setdefault(pair, []).append(l)

        m_num = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        s_num = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        p_num = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        w_den = np.full((GRID_H, GRID_W), 0.95, dtype=np.float32)

        edge_info: List[Dict[str, Any]] = []
        edge_metrics_ml: Dict[Tuple[int, int], Dict[str, float]] = {}
        classified_edges: List[Tuple[Tuple[int, int], str, float, float, float, float, float, float, float, float]] = []
        edge_rn_map: Dict[Tuple[int, int], float] = {}
        edge_m_vals: Dict[Tuple[int, int], float] = {}
        edge_s_vals: Dict[Tuple[int, int], float] = {}

        edges_high_din = 0
        edges_high_pj = 0
        edge_pjs: List[float] = []
        n_moving_edges = 0

        for (a_id, b_id), group in edge_groups.items():
            p1 = nodes_cfg.get(str(a_id))
            p2 = nodes_cfg.get(str(b_id))
            if not p1 or not p2:
                continue
            x1, y1 = float(p1["x"]), float(p1["y"])
            x2, y2 = float(p2["x"]), float(p2["y"])
            link_len = math.hypot(x2 - x1, y2 - y1)
            if link_len < 0.2:
                continue

            snr_ws = np.array([math.exp(max(-35.0, min(20.0, l.rssi + 75.0)) / 9.0) for l in group], dtype=np.float64)
            snr_ws /= float(np.sum(snr_ws)) + 1e-9

            est_avg = float(sum(w * l.static_smooth for w, l in zip(snr_ws, group)))
            din_avg = float(sum(w * l.dynamic_smooth for w, l in zip(snr_ws, group)))
            br_avg = float(sum(w * l.breath_energy for w, l in zip(snr_ws, group)))
            wk_avg = float(sum(w * l.walk_energy for w, l in zip(snr_ws, group)))
            fs_avg = float(sum(w * l.fast_energy for w, l in zip(snr_ws, group)))
            pj_avg = float(sum(w * l.phase_jitter for w, l in zip(snr_ws, group)))
            sc_avg = float(sum(w * l.sub_corr for w, l in zip(snr_ws, group)))
            br_snr_max = float(max(l.breath_snr for l in group))
            ratio_avg = float(sum(w * l.ratio_std for w, l in zip(snr_ws, group)))
            pj_mean_raw = float(sum(l.phase_jitter for l in group) / len(group))
            edge_pjs.append(pj_mean_raw)

            # Bidirectional asymmetry (0 on unidirectional router links; detects unilateral radio glitches)
            bidir_asym = abs(group[0].dynamic_smooth - group[1].dynamic_smooth) if len(group) >= 2 else 0.0

            # Dynamic noise variance R_n for Tikhonov weighting (higher for weak RSSI / router / walls)
            best_rssi = max(l.rssi for l in group)
            snr_penalty = 1.0 + max(0.0, (-60.0 - best_rssi) / 14.0)
            router_penalty = 3.5 if a_id == 0 else 1.0  # Router HT20-STBC has ~4x higher noise than ESP-NOW mesh
            edge_rn_map[(a_id, b_id)] = self._edge_base_rn.get((a_id, b_id), 1.0) * snr_penalty * router_penalty

            edge_metrics_ml[(a_id, b_id)] = {
                "est": est_avg, "din": din_avg, "breath": br_avg,
                "walk": wk_avg, "fast": fs_avg, "pj": pj_avg,
                "sub_corr": sc_avg, "bidir_asym": bidir_asym,
                "breath_snr": br_snr_max, "ratio_std": ratio_avg,
            }

            if din_avg >= max(2.4, thresh * 1.35):
                edges_high_din += 1
            if pj_avg >= 0.72:
                edges_high_pj += 1

            classes = [l.classification for l in group]
            rpms = [l.breath_rpm for l in group if l.classification == "PERSON_STILL" and l.breath_rpm > 6.0]
            rpm = float(np.median(rpms)) if rpms else 0.0

            if est_avg >= 1.5:
                move_din_req = min(2.35, max(thresh * 1.0, 0.14 * est_avg + 1.30))
                is_moving = (din_avg >= move_din_req) or (
                    din_avg >= 1.55 and wk_avg >= 0.36 and (din_avg / (est_avg + 1.0)) >= 0.25
                )
            else:
                is_moving = (din_avg >= thresh * 0.80) or (din_avg >= thresh * 0.58 and wk_avg >= 0.24)

            dins = [l.dynamic_smooth for l in group]
            eff_dins = [max(l.dynamic_smooth, l.recent_din_peak) for l in group]
            ests = [l.static_smooth for l in group]
            max_din = max(dins)
            is_pet = False  # Pet detection disabled

            is_still = (not is_moving) and (not is_pet) and (
                est_avg >= max(0.95, thresh * 0.60)
                or (br_avg >= 0.22 and br_snr_max >= 2.8 and est_avg >= 0.40 and br_avg > fs_avg * 1.35)
            )

            if is_moving:
                edge_cls = "PERSON_MOVING"
                n_moving_edges += 1
            elif is_pet:
                edge_cls = "PET"
            elif is_still:
                edge_cls = "PERSON_STILL"
            elif "FAN_NOISE" in classes:
                edge_cls = "FAN_NOISE"
            else:
                edge_cls = "EMPTY"

            classified_edges.append(((a_id, b_id), edge_cls, est_avg, din_avg, max_din, rpm, x1, y1, x2, y2))

        edge_w_map = self._edge_w_cache
        edge_geom_map = self._edge_geom_cache
        active_pairs_this_tick: List[Tuple[int, int]] = []

        for (a_id, b_id), edge_cls, est_avg, din_avg, max_din, rpm, x1, y1, x2, y2 in classified_edges:
            if edge_cls == "PET" and n_moving_edges >= 3:
                edge_cls = "EMPTY"

            pair = (a_id, b_id)
            weight = edge_w_map.get(pair)
            if weight is None:
                continue
            active_pairs_this_tick.append(pair)

            w_den += weight * (1.20 if edge_cls in ("EMPTY", "FAN_NOISE") else 1.0)
            val_m_raw = 0.0
            val_s_raw = 0.0
            if edge_cls == "PERSON_MOVING":
                val_m_raw = max(0.45, min(2.4, (din_avg / 2.2) * 0.85 + min(1.0, est_avg / 8.0) * 0.35))
                m_num += weight * val_m_raw
            elif edge_cls == "PERSON_STILL":
                val_s_raw = max(0.40, min(2.4, (est_avg / 4.5) * 0.70 + 0.25))
                s_num += weight * val_s_raw
            elif edge_cls == "PET":
                val_p = min(1.25, max(0.70, max_din * 0.72))
                p_num += weight * val_p

            self._edge_ema_m[pair] = 0.35 * self._edge_ema_m.get(pair, 0.0) + 0.65 * val_m_raw
            self._edge_ema_s[pair] = 0.55 * self._edge_ema_s.get(pair, 0.0) + 0.45 * val_s_raw
            edge_m_vals[pair] = self._edge_ema_m[pair]
            edge_s_vals[pair] = self._edge_ema_s[pair]

            edge_info.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "cls": edge_cls, "rpm": rpm, "est": est_avg})

        # 2) Broadband 2.4 GHz RF Interference (Microwave) score + ML v2 tick
        n_edges = len(edge_groups)
        frac_din = (edges_high_din / n_edges) if n_edges > 0 else 0.0
        frac_pj = (edges_high_pj / n_edges) if n_edges > 0 else 0.0
        med_pj = float(np.median(edge_pjs)) if edge_pjs else 0.0
        self.rf_interference_score = round(min(1.0, frac_din * 0.45 + frac_pj * 0.55), 2)

        ble_nearby_cnt = sum(1 for d in self.ble_devices.values() if d.est_dist_m is not None and d.est_dist_m < 6.0)
        self.ml.tick(edge_metrics_ml, ble_nearby_cnt, now, rf_score=self.rf_interference_score)

        ml_micro = (self.ml.pred_label == "microwave" and self.ml.pred_confidence >= 0.65)
        if (n_edges >= 4 and frac_din >= 0.80 and edges_high_pj >= 4 and med_pj >= 0.55) or ml_micro:
            self._rf_int_streak += 1
            if self._rf_int_streak >= 3 or ml_micro:
                self.rf_interference = True
                self.rf_interference_until = now + 3.0
        else:
            self._rf_int_streak = 0
            if now > self.rf_interference_until:
                self.rf_interference = False

        # 3) Hybrid Wall-Aware Tikhonov/VRTI + Coverage-Normalized RTI fields
        m_tikh = self._solve_tikhonov_field(edge_m_vals, edge_rn_map, alpha=0.55)
        s_tikh = self._solve_tikhonov_field(edge_s_vals, edge_rn_map, alpha=0.55)
        m_cov = m_num / w_den
        s_cov = s_num / w_den
        p_net = p_num / w_den

        # Blend Tikhonov (wall-aware & SNR-optimal) with coverage-normalized Fresnel field
        m_net = 0.60 * m_tikh + 0.40 * m_cov
        s_net = 0.60 * s_tikh + 0.40 * s_cov

        self.motion_map = 0.35 * self.motion_map + 0.65 * m_net
        self.still_map = 0.55 * self.still_map + 0.45 * s_net
        self.pet_map = 0.25 * self.pet_map + 0.75 * p_net

        human_map = np.maximum(self.motion_map, self.still_map) + 0.20 * np.minimum(self.motion_map, self.still_map)
        vis_field = np.maximum(human_map, self.pet_map)
        vis_clean = np.maximum(0.0, vis_field - 0.16)
        peak_vis = max(0.75, float(np.max(vis_clean)))
        vis_sharp = np.power(np.clip(vis_clean / peak_vis, 0.0, 1.0), 1.15)
        self.heatmap = 0.40 * self.heatmap + 0.60 * vis_sharp

        m_clean = np.maximum(0.0, self.motion_map - 0.18)
        peak_m = max(0.65, float(np.max(m_clean)))
        m_sharp = np.power(np.clip(m_clean / peak_m, 0.0, 1.0), 1.15)
        self.motion_heatmap = 0.35 * self.motion_heatmap + 0.65 * m_sharp

        # 4) Predict existing 4x4 Kalman tracks forward (wall-safe)
        for tr in self.tracks.values():
            tr.predict(now, rw, rh, walls=walls)

        # 5) Iterative CLEAN Deconvolution over hybrid Wall-Aware Tikhonov + Fresnel fields
        detections: List[Tuple[float, float, str, float, float]] = []
        ml_empty_veto = (
            self.ml.model is not None
            and self.ml.pred_label == "empty"
            and self.ml.pred_confidence >= 0.88
            and max((l.dynamic_smooth for l in active_links), default=0.0) < thresh * 0.65
        )
        if not self.rf_interference and not ml_empty_veto:
            rem_m = {pair: self._edge_ema_m.get(pair, 0.0) for pair in active_pairs_this_tick}
            rem_s = {pair: self._edge_ema_s.get(pair, 0.0) for pair in active_pairs_this_tick}
            ml_multi_boost = (
                self.ml.model is not None
                and self.ml.pred_label == "multi_people"
                and self.ml.pred_confidence >= 0.78
            )

            primary_peak = 0.0
            primary_is_mov = False
            for it in range(4):
                cm_num = np.zeros((GRID_H, GRID_W), dtype=np.float32)
                cs_num = np.zeros((GRID_H, GRID_W), dtype=np.float32)
                for pair in active_pairs_this_tick:
                    if rem_m[pair] > 0.05:
                        cm_num += edge_w_map[pair] * rem_m[pair]
                    if rem_s[pair] > 0.05:
                        cs_num += edge_w_map[pair] * rem_s[pair]

                cm_tikh = self._solve_tikhonov_field(rem_m, edge_rn_map, alpha=0.55)
                cs_tikh = self._solve_tikhonov_field(rem_s, edge_rn_map, alpha=0.55)
                cm_field = 0.55 * cm_tikh + 0.45 * (cm_num / w_den)
                cs_field = 0.55 * cs_tikh + 0.45 * (cs_num / w_den)
                ch_field = np.maximum(cm_field * 1.25, cs_field) + 0.15 * np.minimum(cm_field, cs_field)

                peak_val = float(np.max(ch_field))
                if it == 0:
                    min_req = 0.36
                elif ml_multi_boost and it == 1:
                    min_req = 0.34
                elif primary_is_mov:
                    # Suppress mirror/echo lobes at opposite node endpoints during motion
                    min_req = max(0.52, primary_peak * 0.58)
                else:
                    min_req = max(0.42, primary_peak * 0.48)
                if peak_val < min_req:
                    break

                flat_idx = int(np.argmax(ch_field))
                r, c = divmod(flat_idx, GRID_W)
                # Require real heatmap support for secondary peaks (prevents ghost targets with no heatmap)
                if it >= 1 and float(self.heatmap[r, c]) < 0.34:
                    break
                r0, r1 = max(0, r - 2), min(GRID_H, r + 3)
                c0, c1 = max(0, c - 2), min(GRID_W, c + 3)
                sub = ch_field[r0:r1, c0:c1]
                m_mask = sub >= (peak_val * 0.82)
                w_sub = np.power(sub[m_mask] / (peak_val + 1e-6), 4.0)
                s_sub = float(np.sum(w_sub)) + 1e-6
                px = float(np.sum(gx[r0:r1, c0:c1][m_mask] * w_sub) / s_sub)
                py = float(np.sum(gy[r0:r1, c0:c1][m_mask] * w_sub) / s_sub)

                mv = float(cm_field[r, c])
                sv = float(cs_field[r, c])
                is_mov_det = (mv >= 0.22 and mv >= sv * 0.72)
                if it == 0:
                    primary_peak = peak_val
                    primary_is_mov = is_mov_det

                # Stronger Fresnel cut during motion to suppress opposite-end mirror lobes (e.g. Master <-> Node 3)
                full_cut = 0.22 if is_mov_det else 0.34
                part_cut = 0.12 if is_mov_det else 0.16
                for pair in active_pairs_this_tick:
                    x1, y1, x2, y2, llen, sig = edge_geom_map[pair]
                    ex_p = max(0.0, math.hypot(px - x1, py - y1) + math.hypot(px - x2, py - y2) - llen)
                    pw = math.exp(-ex_p / sig)
                    if pw >= full_cut:
                        rem_m[pair] = 0.0
                        rem_s[pair] = 0.0
                    elif pw >= part_cut:
                        rem_m[pair] *= (1.0 - pw)
                        rem_s[pair] *= (1.0 - pw)

                if all(math.hypot(px - dx, py - dy) >= 1.80 for dx, dy, _, _, _ in detections):
                    if is_mov_det:
                        detections.append((px, py, "PERSON_MOVING", min(1.0, peak_val / 1.1), 0.0))
                    else:
                        near_rpms = [
                            e["rpm"] for e in edge_info
                            if e["cls"] == "PERSON_STILL" and e["rpm"] > 6.0
                            and math.hypot(px - 0.5 * (e["x1"] + e["x2"]), py - 0.5 * (e["y1"] + e["y2"])) < 4.0
                        ]
                        rpm = round(float(np.median(near_rpms)), 1) if near_rpms else 0.0
                        detections.append((px, py, "PERSON_STILL", min(1.0, peak_val / 1.1), rpm))

            # Known BLE devices (person or pet collar) if not already covered by CSI
            known_cfg = self.store.get("known_ble", {})
            for mac, dev in self.ble_devices.items():
                if mac not in known_cfg or dev.est_x is None or dev.est_y is None:
                    continue
                if dev.est_dist_m is not None and dev.est_dist_m > 6.0:
                    continue
                kb = known_cfg[mac]
                ble_kind = "PERSON_STILL"
                if not any(math.hypot(dev.est_x - dx, dev.est_y - dy) < 1.8 for dx, dy, _, _, _ in detections):
                    detections.append((dev.est_x, dev.est_y, ble_kind, 0.55, 0.0))

        # 6) Globally Optimal Hungarian Assignment with Mahalanobis + Wall-Crossing Cost
        used_tracks = set()
        matched_det_indices = set()
        has_moving_det = any(k == "PERSON_MOVING" for _, _, k, _, _ in detections)
        still_req_hits = 12 if has_moving_det else 4

        track_ids = list(self.tracks.keys())
        if detections and track_ids:
            BIG = 1e6
            cost = np.full((len(detections), len(track_ids)), BIG, dtype=np.float64)
            for i, (px, py, kind, _conf, _rpm) in enumerate(detections):
                max_gate = 2.6 if kind == "PET" else 4.4
                for j, tid in enumerate(track_ids):
                    tr = self.tracks[tid]
                    if (tr.kind == "PET") != (kind == "PET"):
                        continue
                    d_euc = math.hypot(px - tr.x, py - tr.y)
                    if d_euc > max_gate:
                        continue
                    d_maha = tr.mahalanobis_dist(px, py)
                    wall_pen = 3.5 * _count_walls_crossed(tr.x, tr.y, px, py, walls)
                    total_c = 0.65 * d_euc + 0.35 * min(6.0, d_maha) + wall_pen
                    if total_c < max_gate + 1.8:
                        cost[i, j] = total_c

            row_ind, col_ind = linear_sum_assignment(cost)
            for i, j in zip(row_ind, col_ind):
                if cost[i, j] >= BIG * 0.5:
                    continue
                px, py, kind, conf, rpm = detections[i]
                tid = track_ids[j]
                tr = self.tracks[tid]
                tr.kind = kind
                tr.update(px, py, now, rw, rh, still_req_hits=still_req_hits, walls=walls)
                tr.confidence = round(conf, 2)
                tr.zone = self._lookup_zone(tr.x, tr.y)
                tr.breath_rpm = rpm if (kind == "PERSON_STILL" and rpm > 0) else 0.0
                tr.ble_name = self._match_known_ble(tr.x, tr.y)
                used_tracks.add(tid)
                matched_det_indices.add(i)

        # Spawn new tracks for unmatched detections
        for i, (px, py, kind, conf, rpm) in enumerate(detections):
            if i in matched_det_indices:
                continue
            tid = self._next_track_id
            self._next_track_id += 1
            tr = TrackedTarget(
                track_id=tid,
                x=round(px, 2),
                y=round(py, 2),
                kind=kind,
                confidence=round(conf, 2),
                zone=self._lookup_zone(px, py),
                breath_rpm=rpm if kind == "PERSON_STILL" else 0.0,
                ble_name=self._match_known_ble(px, py),
                hits=1,
                confirmed=False,
                last_seen=now,
                last_pred_ts=now,
            )
            tr.trail.append({"x": tr.x, "y": tr.y})
            self.tracks[tid] = tr
            used_tracks.add(tid)

        # 7) Active BLE -> 4x4 Kalman Measurement Fusion (low-weight position stabilization)
        known_cfg = self.store.get("known_ble", {})
        for mac, dev in self.ble_devices.items():
            if mac not in known_cfg or dev.est_x is None or dev.est_y is None:
                continue
            kb = known_cfg[mac]
            ble_name = kb.get("name", "")
            ble_is_pet = False
            best_tr = None
            best_d = 2.6
            for tr in self.tracks.values():
                if not tr.confirmed or (tr.kind == "PET") != ble_is_pet:
                    continue
                if _count_walls_crossed(tr.x, tr.y, dev.est_x, dev.est_y, walls) > 0:
                    continue
                d = math.hypot(tr.x - dev.est_x, tr.y - dev.est_y)
                if d < best_d:
                    best_d = d
                    best_tr = tr
            if best_tr is not None:
                best_tr.update(
                    dev.est_x, dev.est_y, now, rw, rh,
                    r_meas=2.25, is_aux_ble=True, walls=walls,
                )
                if ble_name:
                    best_tr.ble_name = ble_name

        # Smart track expiry
        excess_tracks = len(self.tracks) > len(detections)
        for tid in list(self.tracks.keys()):
            tr = self.tracks[tid]
            if not tr.confirmed:
                ttl = 0.45
            elif excess_tracks and tid not in used_tracks:
                ttl = 0.45
            else:
                ttl = 1.4
            if now - tr.last_seen > ttl:
                del self.tracks[tid]

        # 8) Accumulate confirmed targets into 24-hour Traffic Heatmap
        self.traffic_map *= 0.99999
        confirmed_tracks = [t for t in self.tracks.values() if t.confirmed]
        if not self.rf_interference:
            for tr in confirmed_tracks:
                g_tr = np.exp(-((gx - tr.x) ** 2 + (gy - tr.y) ** 2) / 0.45)
                self.traffic_map += g_tr * (0.04 if tr.kind == "PERSON_MOVING" else 0.015)
        if now - self._last_traffic_save > 60.0:
            self._last_traffic_save = now
            save_traffic_grid({"ts": round(now, 1), "grid": np.round(self.traffic_map, 3).tolist()})

        if self._baseline_dirty and self.cal_state != "capturing":
            self._persist_baselines()
            self._baseline_dirty = False
            self._last_baseline_save = now
        elif (not self.rf_interference) and self.cal_state != "capturing" and (now - self._last_baseline_save > 180.0):
            self._last_baseline_save = now
            updated = False
            for k, l in self.links.items():
                if l.empty_baseline is not None and l.classification == "EMPTY" and (now - l.last_ts) < 5.0:
                    self._saved_baselines[k] = {
                        "empty": [round(float(v), 3) for v in l.empty_baseline],
                        "weights": [round(float(v), 5) for v in l.sub_weights],
                        "empty_rssi": round(float(l.empty_rssi), 2) if l.empty_rssi is not None else None,
                        "rssi_nf": round(float(l.rssi_nf), 2),
                        "empty_ratio_std": round(float(l.empty_ratio_std), 3),
                        "nf_static": round(float(l.noise_floor_static), 3),
                        "nf_dyn": round(float(l.noise_floor_dyn), 3),
                        "ts": round(now, 1),
                    }
                    updated = True
            if updated:
                save_baseline(self._saved_baselines)

        # 9) Per-zone occupancy & Global summary
        self.zone_occupancy = {}
        for z in self.store.get("zones", []):
            zname = z["name"]
            z_tr = [t for t in confirmed_tracks if t.zone == zname]
            self.zone_occupancy[zname] = {
                "occupied": len(z_tr) > 0,
                "people_moving": sum(1 for t in z_tr if t.kind == "PERSON_MOVING"),
                "people_still": sum(1 for t in z_tr if t.kind == "PERSON_STILL"),
                "pets": sum(1 for t in z_tr if t.kind == "PET"),
            }

        if not active_links:
            self.global_class = "EMPTY"
            self.global_label = "Waiting for CSI packets..."
            self.global_motion = 0.0
            self.global_breath_rpm = 0.0
            self.unknown_presence = False
            return

        self.global_motion = max(l.delta_smooth for l in active_links)
        self.motion_history.append(round(self.global_motion, 3))

        if self.rf_interference:
            self.global_class = "RF_INTERFERENCE"
            self.global_label = "2.4 GHz RF INTERFERENCE (Microwave / broadband noise) — Tracking paused"
            self.global_breath_rpm = 0.0
            self.unknown_presence = False
            return

        # Only report global_breath_rpm from validated PERSON_STILL links!
        still_rpms = [l.breath_rpm for l in active_links if l.classification == "PERSON_STILL" and l.breath_rpm > 6.0]
        self.global_breath_rpm = round(float(np.median(still_rpms)), 1) if still_rpms else 0.0

        n_mov = sum(1 for t in confirmed_tracks if t.kind == "PERSON_MOVING")
        n_still = sum(1 for t in confirmed_tracks if t.kind == "PERSON_STILL")
        n_pet = sum(1 for t in confirmed_tracks if t.kind == "PET")
        known_present = any(t.ble_name for t in confirmed_tracks)
        self.unknown_presence = (n_mov + n_still > 0) and (not known_present)

        parts = []
        if n_mov:
            parts.append(f"{n_mov} {'people' if n_mov > 1 else 'person'} moving")
        if n_still:
            parts.append(f"{n_still} still")
        if n_pet:
            parts.append(f"{n_pet} pet{'s' if n_pet > 1 else ''}")

        ml_suffix = ""
        if self.ml.pred_label and self.ml.pred_confidence >= 0.55:
            ml_suffix = f" · ML: {self.ml.status(now)['prediction_text']} ({int(self.ml.pred_confidence * 100)}%)"

        if n_mov > 0:
            self.global_class = "PERSON_MOVING"
            self.global_label = "DETECTED: " + " + ".join(parts) + ml_suffix
        elif n_still > 0:
            self.global_class = "PERSON_STILL"
            self.global_label = "STATIC PRESENCE: " + " + ".join(parts) + ml_suffix
        elif n_pet > 0:
            self.global_class = "PET"
            self.global_label = "PET DETECTED: " + " + ".join(parts) + ml_suffix
        elif any(l.classification == "FAN_NOISE" for l in active_links):
            self.global_class = "FAN_NOISE"
            self.global_label = "Periodic interference filtered (possible fan)"
        else:
            self.global_class = "EMPTY"
            self.global_label = "Area clear" + ml_suffix

    def _match_known_ble(self, x: float, y: float) -> str:
        known_cfg = self.store.get("known_ble", {})
        best_name = ""
        best_d = 2.6
        for mac, dev in self.ble_devices.items():
            if mac in known_cfg and dev.est_x is not None and dev.est_y is not None:
                d = math.hypot(x - dev.est_x, y - dev.est_y)
                if d < best_d:
                    best_d = d
                    best_name = known_cfg[mac].get("name", "")
        return best_name

    def _lookup_zone(self, x: float, y: float) -> str:
        for z in self.store.get("zones", []):
            x1, x2 = min(z["x1"], z["x2"]), max(z["x1"], z["x2"])
            y1, y2 = min(z["y1"], z["y2"]), max(z["y1"], z["y2"])
            if x1 <= x <= x2 and y1 <= y <= y2:
                return z["name"]
        return "General area"

    # ========================================================================
    # Auto-Layout Nodes by Pairwise RSSI (2D MDS / Spring-Force)
    # ========================================================================
    def auto_layout_nodes(self) -> Dict[str, Any]:
        rw = float(self.store["room"]["width_m"])
        rh = float(self.store["room"]["height_m"])
        max_d = min(rw, rh) * 0.80

        pair_rssis: Dict[Tuple[int, int], List[float]] = {}
        for l in self.links.values():
            if l.pkt_count < 3:
                continue
            a, b = min(l.tx_node, l.rx_node), max(l.tx_node, l.rx_node)
            if a == b or a not in (0, 1, 2, 3) or b not in (0, 1, 2, 3):
                continue
            pair_rssis.setdefault((a, b), []).append(l.rssi)

        dists: Dict[Tuple[int, int], float] = {}
        for pair, vals in pair_rssis.items():
            best_rssi = float(np.max(vals))
            d = 10.0 ** ((-38.0 - best_rssi) / (10.0 * 2.7))
            dists[pair] = float(max(0.8, min(max_d, d)))

        if not dists:
            return {"ok": False, "reason": "Not enough RSSI links yet", "distances": {}}

        cx, cy = rw * 0.5, rh * 0.5
        pos = {
            0: np.array([cx, cy], dtype=np.float64),
            1: np.array([cx + dists.get((0, 1), 2.5) * math.cos(0.3), cy + dists.get((0, 1), 2.5) * math.sin(0.3)], dtype=np.float64),
            2: np.array([cx + dists.get((0, 2), dists.get((1, 2), 3.0)) * math.cos(2.4), cy + dists.get((0, 2), dists.get((1, 2), 3.0)) * math.sin(2.4)], dtype=np.float64),
            3: np.array([cx + dists.get((0, 3), dists.get((1, 3), 3.5)) * math.cos(4.5), cy + dists.get((0, 3), dists.get((1, 3), 3.5)) * math.sin(4.5)], dtype=np.float64),
        }

        for _ in range(250):
            forces = {i: np.zeros(2, dtype=np.float64) for i in range(4)}
            for (a, b), target_d in dists.items():
                vec = pos[b] - pos[a]
                cur_d = float(np.linalg.norm(vec)) + 1e-6
                f = (vec / cur_d) * (cur_d - target_d) * 0.12
                forces[a] += f
                forces[b] -= f
            for a in range(4):
                for b in range(a + 1, 4):
                    if (a, b) not in dists:
                        vec = pos[b] - pos[a]
                        cur_d = float(np.linalg.norm(vec)) + 1e-6
                        if cur_d < 1.8:
                            push = (vec / cur_d) * (1.8 - cur_d) * 0.06
                            forces[a] -= push
                            forces[b] += push
            for i in (1, 2, 3):
                pos[i] += forces[i]

        pts = np.stack([pos[i] for i in range(4)])
        min_xy, max_xy = np.min(pts, axis=0), np.max(pts, axis=0)
        span = max_xy - min_xy
        pad_x, pad_y = rw * 0.12, rh * 0.12
        avail_w, avail_h = max(1.0, rw - 2 * pad_x), max(1.0, rh - 2 * pad_y)
        scale = min(1.0, avail_w / max(span[0], 0.5), avail_h / max(span[1], 0.5))
        center_pts = (min_xy + max_xy) * 0.5
        room_center = np.array([rw * 0.5, rh * 0.5])

        out_nodes = {}
        for i in range(4):
            p = (pos[i] - center_pts) * scale + room_center
            x = round(float(max(0.5, min(rw - 0.5, p[0]))), 2)
            y = round(float(max(0.5, min(rh - 0.5, p[1]))), 2)
            self.store["nodes"][str(i)]["x"] = x
            self.store["nodes"][str(i)]["y"] = y
            out_nodes[str(i)] = {"x": x, "y": y}

        return {
            "ok": True,
            "nodes": out_nodes,
            "distances_m": {f"N{a}-N{b}": round(d, 2) for (a, b), d in dists.items()},
        }

    # ========================================================================
    # RF Wall / Obstacle Attenuation Scanner
    # ========================================================================
    def capture_attenuation_point(self, x: float, y: float, scanner_node: int = 3) -> Dict[str, Any]:
        now = time.time()
        nodes_cfg = self.store["nodes"]
        excess_list, mp_list, rssi_list = [], [], []

        for l in self.links.values():
            if (now - l.last_ts) > 5.0:
                continue
            if l.tx_node == scanner_node or l.rx_node == scanner_node:
                anchor_id = l.rx_node if l.tx_node == scanner_node else l.tx_node
                anc = nodes_cfg.get(str(anchor_id))
                if not anc:
                    continue
                dist = max(0.5, math.hypot(x - float(anc["x"]), y - float(anc["y"])))
                expected_rssi = -36.0 - 20.0 * math.log10(dist)
                excess_list.append(max(0.0, expected_rssi - l.rssi))
                mp_list.append(l.multipath_spread)
                rssi_list.append(l.rssi)

        if not excess_list:
            for l in self.links.values():
                if (now - l.last_ts) <= 5.0:
                    excess_list.append(max(0.0, (-38.0 - l.rssi) * 0.45))
                    mp_list.append(l.multipath_spread)
                    rssi_list.append(l.rssi)

        pt = {
            "x": round(x, 2),
            "y": round(y, 2),
            "excess_db": round(float(np.mean(excess_list)) if excess_list else 0.0, 1),
            "multipath": round(float(np.mean(mp_list)) if mp_list else 0.0, 2),
            "rssi_avg": round(float(np.mean(rssi_list)) if rssi_list else -70.0, 1),
            "ts": round(now, 1),
        }
        self.store.setdefault("attenuation_points", []).append(pt)
        return pt

    def build_attenuation_grid(self) -> Optional[List[List[float]]]:
        pts = self.store.get("attenuation_points", [])
        if not pts:
            return None
        rw = float(self.store["room"]["width_m"])
        rh = float(self.store["room"]["height_m"])
        xs = np.linspace(0.0, rw, GRID_W, dtype=np.float32)
        ys = np.linspace(0.0, rh, GRID_H, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)

        num = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        den = np.zeros((GRID_H, GRID_W), dtype=np.float32) + 1e-4
        for p in pts:
            d2 = (gx - float(p["x"])) ** 2 + (gy - float(p["y"])) ** 2
            w = np.exp(-d2 / 0.85)
            opacity = min(1.0, max(0.0, float(p["excess_db"]) / 18.0))
            num += w * opacity
            den += w
        return np.round(np.clip(num / den, 0.0, 1.0), 2).tolist()

    # ========================================================================
    # Demo Simulator
    # ========================================================================
    def tick_simulator(self) -> None:
        if not self.sim_enabled:
            return
        now = time.time()
        self._sim_phase += 0.10
        rw = float(self.store["room"]["width_m"])
        rh = float(self.store["room"]["height_m"])

        entities = []
        if self._sim_mode == "multi":
            entities = [
                ("PERSON_MOVING", rw * 0.28 + math.cos(self._sim_phase * 0.35) * 1.1, rh * 0.45 + math.sin(self._sim_phase * 0.35) * 1.0),
                ("PERSON_STILL", rw * 0.72, rh * 0.28),
            ]
        elif self._sim_mode == "walking":
            entities = [("PERSON_MOVING", rw * 0.5 + math.cos(self._sim_phase * 0.25) * (rw * 0.25), rh * 0.5 + math.sin(self._sim_phase * 0.35) * (rh * 0.25))]
        elif self._sim_mode == "breathing":
            entities = [("PERSON_STILL", rw * 0.35, rh * 0.55)]

        nodes_cfg = self.store["nodes"]
        pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (2, 1), (2, 3), (3, 2), (1, 3), (3, 1)]
        for nid, chip in [(1, 1), (2, 1), (3, 2)]:
            nr = self.nodes.get(nid)
            if nr is None or nr.simulated or (now - nr.last_seen > 5.0):
                self._update_node_seen(nid, chip, 6, now, simulated=True)

        base_curve = 24.0 + 4.0 * np.sin(np.linspace(0, 3.14, NUM_SUBCARRIERS))
        sub_phase_sign = np.cos(np.linspace(0, 2.5 * np.pi, NUM_SUBCARRIERS))
        sim_t = self._sim_phase
        for tx, rx in pairs:
            key = f"{tx}->{rx}"
            existing = self.links.get(key)
            if existing and not self.nodes.get(rx, NodeRuntime(rx)).simulated and (now - existing.last_ts < 1.5):
                continue
            p1, p2 = nodes_cfg.get(str(tx)), nodes_cfg.get(str(rx))
            if not p1 or not p2:
                continue
            llen = max(0.5, math.hypot(p2["x"] - p1["x"], p2["y"] - p1["y"]))
            wave = np.random.normal(0, 0.10, NUM_SUBCARRIERS)
            # First 30 ticks (3.0s) calibrate clean empty baseline before spawning demo targets
            if sim_t > 3.0:
                for kind, ex, ey in entities:
                    d1 = math.hypot(ex - p1["x"], ey - p1["y"])
                    d2 = math.hypot(ex - p2["x"], ey - p2["y"])
                    prox = math.exp(-max(0.0, d1 + d2 - llen) / 0.85)
                    if kind == "PERSON_MOVING":
                        wave += prox * sub_phase_sign * (3.5 + 3.2 * math.sin(2.0 * math.pi * 1.3 * sim_t + tx))
                    elif kind == "PERSON_STILL":
                        # Realistic 16.8 RPM (0.28 Hz) chest modulation across subcarriers with Fresnel phase signs
                        wave += prox * sub_phase_sign * (2.6 + 0.9 * math.sin(2.0 * math.pi * 0.28 * sim_t))
                    elif kind == "PET":
                        wave += prox * sub_phase_sign * (1.2 + 1.6 * math.sin(2.0 * math.pi * 3.8 * sim_t))
            subs = np.clip(base_curve + wave, 1.0, 255.0).astype(np.float32)
            self._process_csi_sample(
                tx_node=tx, rx_node=rx, rssi=-42.0 - 10.0 * math.log10(llen),
                noise=-95.0, seq=int(sim_t * 20) & 0xFFFF, amp_mean=float(np.mean(subs)),
                amp_std=float(np.std(subs)), phase_jitter=0.22, channel=6, subs=subs,
                now=now, cap_ts=self.started_at + sim_t, ratio_std=0.05, v2_metrics=True,
            )

    # ========================================================================
    # Snapshots (WebSocket Dashboard & Home Assistant Flat Sensor JSON)
    # ========================================================================
    def step_and_snapshot(self) -> Dict[str, Any]:
        now = time.time()
        self._tick_calibration(now)
        self._update_ble_positions(now)
        self._compute_rti_and_fusion(now)

        nodes_out = []
        for nid in (0, 1, 2, 3):
            cfg = self.store["nodes"].get(str(nid), {"id": nid, "name": f"Nodo {nid}", "x": 1.0, "y": 1.0})
            rt = self.nodes.get(nid)
            online = (nid == 0 and any(l.tx_node == 0 and now - l.last_ts < 4.0 for l in self.links.values())) or (
                rt is not None and (now - rt.last_seen) < 5.0
            )
            nodes_out.append({
                "id": nid,
                "name": cfg.get("name", f"Nodo {nid}"),
                "chip": rt.chip_type if rt else cfg.get("chip", "ESP32"),
                "x": cfg["x"],
                "y": cfg["y"],
                "online": online,
                "simulated": rt.simulated if rt else False,
                "channel": rt.channel if rt else 0,
                "mac": rt.mac if rt else "",
                "free_heap_kb": rt.free_heap_kb if rt else 0,
                "csi_rx_total": rt.csi_rx_total if rt else 0,
            })

        links_out = []
        for key, l in sorted(self.links.items()):
            active = (now - l.last_ts) < 5.0
            links_out.append({
                "key": key,
                "tx": l.tx_node,
                "rx": l.rx_node,
                "active": active,
                "rssi": round(l.rssi, 1),
                "noise": round(l.noise_floor, 1),
                "delta": round(l.delta_smooth, 2),
                "static_shift": round(l.static_smooth, 2),
                "dynamic_delta": round(l.dynamic_smooth, 2),
                "multipath": round(l.multipath_spread, 2),
                "phase_jitter": round(l.phase_jitter, 2),
                "ratio_std": round(l.ratio_std, 2),
                "sub_corr": round(l.sub_corr, 2),
                "breath_snr": round(l.breath_snr, 2),
                "breath_acorr": round(l.breath_acorr, 2),
                "v2": l.v2_metrics,
                "fs_hz": round(l.fs_hz, 1),
                "class": l.classification,
                "breath_rpm": round(l.breath_rpm, 1),
                "breath_energy": round(l.breath_energy, 3),
                "walk_energy": round(l.walk_energy, 3),
                "fast_energy": round(l.fast_energy, 3),
                "pkt_count": l.pkt_count,
                "amp": [round(float(v), 1) for v in l.last_amp],
                "base": [round(float(v), 1) for v in l.empty_baseline] if l.empty_baseline is not None else [],
                "spec_f": l.spectrum_freqs,
                "spec_m": l.spectrum_mags,
            })

        known_ble = self.store.get("known_ble", {})
        ble_out = []
        for mac, d in sorted(self.ble_devices.items(), key=lambda kv: max(kv[1].rssi_by_node.values(), default=-120), reverse=True)[:25]:
            kb = known_ble.get(mac)
            rssi_std = round(float(np.std(d.rssi_hist)), 2) if len(d.rssi_hist) >= 4 else 0.0
            valid_obs = sum(1 for v in d.rssi_by_node.values() if v >= -86.0)
            ble_out.append({
                "mac": mac,
                "vendor": d.vendor,
                "known": kb is not None,
                "name": kb["name"] if kb else "",
                "kind": kb.get("kind", "person") if kb else "unknown",
                "rssi_by_node": {str(k): round(v, 1) for k, v in d.rssi_by_node.items()},
                "observers": valid_obs,
                "x": d.est_x,
                "y": d.est_y,
                "dist_m": d.est_dist_m,
                "rssi_std": rssi_std,
                "stationary": len(d.rssi_hist) >= 8 and rssi_std < 1.2,
                "age_s": round(now - d.last_seen, 1),
            })

        confirmed = [t for t in sorted(self.tracks.values(), key=lambda x: x.track_id) if t.confirmed]
        targets_out = [
            {
                "id": t.track_id,
                "x": t.x,
                "y": t.y,
                "vx": round(t.vx, 2),
                "vy": round(t.vy, 2),
                "kind": t.kind,
                "confidence": t.confidence,
                "zone": t.zone,
                "breath_rpm": t.breath_rpm,
                "ble_name": t.ble_name,
                "trail": list(t.trail),
            }
            for t in confirmed
        ]

        counts = {
            "people_moving": sum(1 for t in targets_out if t["kind"] == "PERSON_MOVING"),
            "people_still": sum(1 for t in targets_out if t["kind"] == "PERSON_STILL"),
            "pets": sum(1 for t in targets_out if t["kind"] == "PET"),
            "total": len(targets_out),
        }

        t_max = float(np.max(self.traffic_map))
        traffic_norm = np.round(self.traffic_map / t_max, 2).tolist() if t_max > 0.05 else None

        return {
            "ts": round(now, 2),
            "udp_rx_total": self.udp_rx_total,
            "sim_enabled": self.sim_enabled,
            "sim_mode": self._sim_mode,
            "room": self.store["room"],
            "walls": self.store["walls"],
            "zones": self.store["zones"],
            "settings": self.store["settings"],
            "nodes": nodes_out,
            "links": links_out,
            "ble": ble_out,
            "targets": targets_out,
            "counts": counts,
            "zone_occupancy": self.zone_occupancy,
            "calibration": {
                "state": self.cal_state,
                "message": self.cal_message,
                "persisted_links": len(self._saved_baselines),
            },
            "rf_interference": {
                "active": self.rf_interference,
                "score": self.rf_interference_score,
            },
            "ml": self.ml.status(now),
            "global": {
                "class": self.global_class,
                "label": self.global_label,
                "motion": round(self.global_motion, 2),
                "breath_rpm": self.global_breath_rpm,
                "unknown_presence": self.unknown_presence,
                "history": list(self.motion_history),
            },
            "heatmap": np.round(self.heatmap, 2).tolist(),
            "motion_heatmap": np.round(self.motion_heatmap, 2).tolist(),
            "traffic_24h": traffic_norm,
            "attenuation_points": self.store.get("attenuation_points", []),
            "attenuation_grid": self.build_attenuation_grid(),
        }

    def ha_payload(self, snap: Dict[str, Any]) -> Dict[str, Any]:
        """Clean flat JSON payload optimized for Home Assistant MQTT & REST sensors."""
        c = snap["counts"]
        g = snap["global"]
        ml = snap["ml"]
        known_ble_names = [b["name"] for b in snap["ble"] if b["known"] and (b["dist_m"] or 99) < 7.0]
        return {
            "presence": (c["people_moving"] + c["people_still"]) > 0,
            "unknown_presence": g["unknown_presence"],
            "rf_interference": snap["rf_interference"]["active"],
            "class": g["class"],
            "label": g["label"],
            "people_moving": c["people_moving"],
            "people_still": c["people_still"],
            "pets": c["pets"],
            "total_entities": c["total"],
            "breath_rpm": g["breath_rpm"],
            "motion": g["motion"],
            "active_links": sum(1 for l in snap["links"] if l["active"]),
            "ble_total": len(snap["ble"]),
            "ble_known": ", ".join(known_ble_names) if known_ble_names else "none",
            "ml_scene": ml["prediction"] or "untrained",
            "ml_confidence": ml["confidence"],
            "zones": snap["zone_occupancy"],
        }
