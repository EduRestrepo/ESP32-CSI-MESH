import math
import struct
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.ml_classifier import SceneMlClassifier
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

NUM_SUBCARRIERS = 32
GRID_W = 40
GRID_H = 30

# Struct formats matching firmware/include/protocol.h (#pragma pack(1))
FMT_HEADER = "<HBBI"
FMT_CSI_PKT = "<HBBIBB" + "BBbbHHHHBBH32B"      # 58 bytes
FMT_BLE_HDR = "<HBBIBB"                          # 10 bytes
FMT_BLE_ITEM = "<6BbBbBH"                        # 12 bytes
FMT_HEARTBEAT = "<HBBIBBBBb6BHII"                # 29 bytes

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


@dataclass
class LinkState:
    key: str
    tx_node: int
    rx_node: int
    empty_baseline: Optional[np.ndarray] = None
    dynamic_baseline: Optional[np.ndarray] = None
    calibrating_samples: List[np.ndarray] = field(default_factory=list)
    noise_floor_static: float = 0.8
    noise_floor_dyn: float = 0.7
    last_amp: np.ndarray = field(default_factory=lambda: np.zeros(NUM_SUBCARRIERS, dtype=np.float32))
    rssi: float = -70.0
    noise_floor: float = -95.0
    multipath_spread: float = 0.0
    phase_jitter: float = 0.0
    channel: int = 0
    seq: int = 0
    pkt_count: int = 0
    last_ts: float = 0.0

    delta_hist: deque = field(default_factory=lambda: deque(maxlen=220))
    ts_hist: deque = field(default_factory=lambda: deque(maxlen=220))
    mean_hist: deque = field(default_factory=lambda: deque(maxlen=220))

    static_shift: float = 0.0
    static_smooth: float = 0.0
    dynamic_delta: float = 0.0
    dynamic_smooth: float = 0.0
    delta: float = 0.0
    delta_smooth: float = 0.0
    recent_din_peak: float = 0.0
    still_no_breath_since: float = 0.0
    fs_hz: float = 0.0
    breath_energy: float = 0.0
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
    """2D Constant-Velocity Kalman Filter target with birth hysteresis & speed clamp."""
    track_id: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    # 4x4 state covariance diagonal approximation for fast, rock-solid 10 Hz updates
    p_pos: float = 1.0
    p_vel: float = 1.0
    kind: str = "PERSON_MOVING"
    confidence: float = 0.5
    zone: str = "General area"
    breath_rpm: float = 0.0
    ble_name: str = ""
    hits: int = 1                 # Birth hysteresis: requires >=3 consecutive hits to display!
    confirmed: bool = False
    last_seen: float = 0.0
    last_pred_ts: float = 0.0
    trail: deque = field(default_factory=lambda: deque(maxlen=22))

    def predict(self, now: float, rw: float, rh: float) -> None:
        dt = max(0.02, min(0.5, now - self.last_pred_ts)) if self.last_pred_ts > 0 else 0.1
        self.last_pred_ts = now
        # Dampen velocity smoothly so stationary targets stop dead without overshooting
        self.vx *= 0.80
        self.vy *= 0.80
        # Physical human max indoor walking speed clamp (2.4 m/s)
        spd = math.hypot(self.vx, self.vy)
        if spd > 2.4:
            scale = 2.4 / spd
            self.vx *= scale
            self.vy *= scale
        self.x = round(max(0.2, min(rw - 0.2, self.x + self.vx * dt)), 2)
        self.y = round(max(0.2, min(rh - 0.2, self.y + self.vy * dt)), 2)
        self.p_pos += 0.25 * dt
        self.p_vel += 0.50 * dt

    def update(self, mx: float, my: float, now: float, rw: float, rh: float, still_req_hits: int = 4) -> None:
        dt = max(0.05, min(0.5, now - self.last_seen)) if self.last_seen > 0 else 0.1
        r_meas = 0.25
        k_pos = self.p_pos / (self.p_pos + r_meas)
        innov_x = mx - self.x
        innov_y = my - self.y
        # Allow responsive handover across sparse node corridors (up to ~3.2 m/s, 0.75 m per 10 Hz step)
        max_step = max(0.75, 3.2 * dt)
        step_d = math.hypot(innov_x, innov_y)
        if step_d > max_step:
            innov_x *= max_step / step_d
            innov_y *= max_step / step_d

        new_x = max(0.2, min(rw - 0.2, self.x + k_pos * innov_x))
        new_y = max(0.2, min(rh - 0.2, self.y + k_pos * innov_y))
        self.vx = 0.50 * self.vx + 0.50 * ((new_x - self.x) / dt)
        self.vy = 0.50 * self.vy + 0.50 * ((new_y - self.y) / dt)
        self.x = round(new_x, 2)
        self.y = round(new_y, 2)
        self.p_pos = max(0.22, (1.0 - k_pos) * self.p_pos)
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

        # Persisted per-link empty-room baselines loaded from disk
        self._saved_baselines: Dict[str, Any] = load_baseline()
        self._baseline_dirty: bool = False
        self._last_baseline_save: float = time.time()

        # Smart Quiet Calibration state ("Auto-Wait" for stillness before locking baseline)
        self.cal_state: str = "idle"      # idle | waiting_quiet | capturing | done
        self.cal_message: str = ""
        self.cal_started_at: float = 0.0
        self.cal_quiet_since: float = 0.0

        # RF 2.4 GHz Broadband / Microwave Interference detector
        self.rf_interference: bool = False
        self.rf_interference_score: float = 0.0
        self.rf_interference_until: float = 0.0
        self._rf_int_streak: int = 0

        # Multi-layer 2D RTI heatmaps & per-edge smoothed energies for CLEAN deconvolution
        self.heatmap = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        self.motion_heatmap = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        self.motion_map = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        self.still_map = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        self.pet_map = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        self._edge_ema_m: Dict[Tuple[int, int], float] = {}
        self._edge_ema_s: Dict[Tuple[int, int], float] = {}

        # Cached 2D grid & Fresnel weight matrices (recomputed only when room size or node coords change)
        self._grid_cache_key: Optional[Any] = None
        self._gx: Optional[np.ndarray] = None
        self._gy: Optional[np.ndarray] = None
        self._ble_gx: Optional[np.ndarray] = None
        self._ble_gy: Optional[np.ndarray] = None
        self._edge_w_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self._edge_geom_cache: Dict[Tuple[int, int], Tuple[float, float, float, float, float, float]] = {}

        # 24-hour accumulated traffic heatmap (persisted periodically to disk)
        self.traffic_map = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        self._last_traffic_save: float = time.time()
        self._load_persisted_traffic()

        # 2D Kalman multi-target tracker
        self.tracks: Dict[int, TrackedTarget] = {}
        self._next_track_id: int = 1

        # Block 2: Trainable ML Scene Classifier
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
                    "nf_static": round(float(l.noise_floor_static), 3),
                    "nf_dyn": round(float(l.noise_floor_dyn), 3),
                    "ts": round(time.time(), 1),
                }
        if payload:
            self._saved_baselines.update(payload)
            save_baseline(self._saved_baselines)

    # ========================================================================
    # UDP Binary Packet Ingestion
    # ========================================================================
    def ingest_udp(self, data: bytes) -> None:
        if len(data) < 8:
            return
        magic, ver, pkt_type, _master_ms = struct.unpack_from(FMT_HEADER, data, 0)
        if magic != PROTO_MAGIC or ver != PROTO_VERSION:
            return

        self.udp_rx_total += 1
        now = time.time()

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
            subs = np.array(fields[17:17 + NUM_SUBCARRIERS], dtype=np.float32)

            self._update_node_seen(rx_node, rx_chip, channel, now, simulated=False)
            if tx_node in (1, 2, 3):
                self._update_node_seen(tx_node, None, channel, now, simulated=False)

            self._process_csi_sample(
                tx_node=tx_node, rx_node=rx_node, rssi=rssi, noise=noise, seq=seq,
                amp_mean=amp_mean, amp_std=amp_std, phase_jitter=phase_jitter,
                channel=channel, subs=subs, now=now,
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
        """If smart_wait=True, waits up to 8s for links to settle (no walking/microwave)
        before freezing & persisting empty_baseline to disk!"""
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
            link.calibrating_samples.clear()
            link.delta_hist.clear()
            link.ts_hist.clear()
            link.mean_hist.clear()
            link.static_shift = 0.0
            link.static_smooth = 0.0
            link.dynamic_delta = 0.0
            link.dynamic_smooth = 0.0
            link.delta = 0.0
            link.delta_smooth = 0.0
            link.classification = "EMPTY"
        self.tracks.clear()
        self.motion_history.clear()
        self._baseline_dirty = True

    def _tick_calibration(self, now: float) -> None:
        if self.cal_state == "waiting_quiet":
            active = [l for l in self.links.values() if now - l.last_ts < 4.0]
            # Check if scene is calm (no microwave and low dynamic delta across links)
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
                # Fallback timeout after 10 s so manual click always completes eventually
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
    # Dual-Baseline CSI Signal Processing & FFT Classifier
    # ========================================================================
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
    ) -> None:
        key = f"{tx_node}->{rx_node}"
        link = self.links.get(key)
        if link is None:
            link = LinkState(key=key, tx_node=tx_node, rx_node=rx_node)
            # Restore persisted clean baseline from disk if available (survives Docker restarts!)
            saved = self._saved_baselines.get(key)
            if saved and len(saved.get("empty", [])) == NUM_SUBCARRIERS and self.cal_state != "capturing":
                arr = np.array(saved["empty"], dtype=np.float32)
                link.empty_baseline = arr.copy()
                link.dynamic_baseline = arr.copy()
                link.noise_floor_static = float(saved.get("nf_static", 0.8))
                link.noise_floor_dyn = float(saved.get("nf_dyn", 0.7))
            self.links[key] = link

        link.rssi = 0.7 * link.rssi + 0.3 * rssi if link.pkt_count > 0 else rssi
        link.noise_floor = noise
        link.multipath_spread = 0.7 * link.multipath_spread + 0.3 * amp_std if link.pkt_count > 0 else amp_std
        link.phase_jitter = phase_jitter
        link.channel = channel
        link.seq = seq
        link.pkt_count += 1
        link.last_ts = now
        link.last_amp = subs

        mean_val = float(np.mean(subs)) + 1e-3
        norm_subs = subs * (25.0 / mean_val)

        if link.empty_baseline is None:
            link.calibrating_samples.append(norm_subs)
            if len(link.calibrating_samples) >= 28:
                stack = np.stack(link.calibrating_samples)
                med = np.median(stack, axis=0).astype(np.float32)
                link.empty_baseline = med.copy()
                link.dynamic_baseline = med.copy()
                diffs = stack - med
                rms_per_frame = np.sqrt(np.mean(diffs * diffs, axis=1))
                frame_to_frame = np.diff(stack, axis=0)
                dyn_per_frame = np.sqrt(np.mean(frame_to_frame * frame_to_frame, axis=1))
                cap = 1.25 if link.rssi > -68.0 else (1.85 if link.rssi > -78.0 else 2.40)
                link.noise_floor_static = float(min(cap, max(0.45, np.percentile(rms_per_frame, 55))))
                link.noise_floor_dyn = float(min(cap, max(0.40, np.percentile(dyn_per_frame, 55))))
                link.calibrating_samples.clear()
                if not self._saved_baselines.get(key):
                    self._baseline_dirty = True
            return

        diff_static = norm_subs - link.empty_baseline
        raw_static_rms = float(np.sqrt(np.mean(diff_static * diff_static)))
        static_rms = max(0.0, raw_static_rms - link.noise_floor_static * 0.75)

        diff_dyn = norm_subs - link.dynamic_baseline
        raw_dyn_rms = float(np.sqrt(np.mean(diff_dyn * diff_dyn)))
        link.dynamic_baseline = 0.93 * link.dynamic_baseline + 0.07 * norm_subs
        dyn_rms = max(0.0, raw_dyn_rms - link.noise_floor_dyn * 0.75)

        thresh = float(self.store["settings"].get("motion_threshold", 1.8))
        if not self.rf_interference:
            if static_rms < thresh * 0.35 and dyn_rms < thresh * 0.25:
                link.empty_baseline = 0.996 * link.empty_baseline + 0.004 * norm_subs
                link.noise_floor_dyn = 0.995 * link.noise_floor_dyn + 0.005 * max(0.4, raw_dyn_rms)
                link.still_no_breath_since = 0.0
            elif (
                (link.dynamic_smooth < 0.38 and link.breath_energy < 0.16 and link.static_smooth > 0.65)
                or (link.static_smooth > 3.5 and link.dynamic_smooth < 0.50 and (link.dynamic_smooth / (link.static_smooth + 1e-3)) < 0.075)
            ):
                # Inanimate static object / door-change / bumped-antenna auto-healer:
                # 1) Small non-breathing object (water bucket / chair): absorbs after 18s.
                # 2) Huge rigidly frozen offset (e.g. node bumped 2cm = lambda/4 or door opened):
                #    din/est < 0.075 continuously for 25s (living seated people have din/est >= 0.10-0.25!).
                req_s = 25.0 if link.static_smooth > 3.5 and link.breath_energy >= 0.16 else 18.0
                if link.still_no_breath_since == 0.0:
                    link.still_no_breath_since = now
                elif now - link.still_no_breath_since >= req_s:
                    link.empty_baseline = 0.980 * link.empty_baseline + 0.020 * norm_subs
            else:
                link.still_no_breath_since = 0.0

        link.static_shift = static_rms
        link.static_smooth = 0.80 * link.static_smooth + 0.20 * static_rms

        phase_weight = 0.20 if link.rssi > -68.0 else 0.05
        dyn_combined = dyn_rms + phase_weight * max(0.0, phase_jitter - 0.6)
        link.dynamic_delta = dyn_combined
        link.dynamic_smooth = 0.45 * link.dynamic_smooth + 0.55 * dyn_combined
        # Short ~2s decaying peak bridges directional lag when a small pet crosses a bidirectional link
        link.recent_din_peak = max(link.dynamic_smooth, link.recent_din_peak * 0.955)

        link.delta = max(dyn_combined, static_rms * 0.85)
        link.delta_smooth = max(link.dynamic_smooth, link.static_smooth * 0.85)

        signed_metric = float(np.mean(diff_static[:16]) - np.mean(diff_static[16:])) + 0.5 * float(np.mean(diff_dyn))
        link.delta_hist.append(link.delta)
        link.mean_hist.append(signed_metric)
        link.ts_hist.append(now)

        if len(link.ts_hist) >= 40 and (link.pkt_count % 5 == 0):
            self._run_fft_classifier(link)
        else:
            self._classify_link(link)

    def _run_fft_classifier(self, link: LinkState) -> None:
        ts = np.array(link.ts_hist, dtype=np.float64)
        span = ts[-1] - ts[0]
        if span < 2.0:
            self._classify_link(link)
            return
        fs = (len(ts) - 1) / span
        link.fs_hz = float(fs)
        if fs < 3.5:
            self._classify_link(link)
            return

        n = min(128, len(ts))
        t_uni = np.linspace(ts[-1] - min(span, 9.0), ts[-1], n)
        sig = np.interp(t_uni, ts, np.array(link.mean_hist, dtype=np.float64))
        sig = sig - np.mean(sig)
        win = np.hanning(n)
        spec = np.abs(np.fft.rfft(sig * win)) / (n / 2.0)
        freqs = np.fft.rfftfreq(n, d=(t_uni[1] - t_uni[0]))

        mask_ui = (freqs >= 0.1) & (freqs <= 6.5)
        link.spectrum_freqs = [round(float(f), 2) for f in freqs[mask_ui][::2]]
        link.spectrum_mags = [round(float(m), 3) for m in spec[mask_ui][::2]]

        def band_stats(f_lo: float, f_hi: float) -> Tuple[float, float, float]:
            m = (freqs >= f_lo) & (freqs <= f_hi)
            if not np.any(m):
                return 0.0, 0.0, 0.0
            vals = spec[m]
            f_band = freqs[m]
            idx = int(np.argmax(vals))
            return float(np.sqrt(np.mean(vals * vals))), float(vals[idx]), float(f_band[idx])

        b_rms, b_peak, b_freq = band_stats(0.15, 0.55)
        w_rms, w_peak, _ = band_stats(0.75, 2.50)
        f_rms, f_peak, _ = band_stats(2.60, 6.50)

        link.breath_energy = b_rms
        link.breath_rpm = b_freq * 60.0 if b_peak > 0.15 else 0.0
        link.walk_energy = w_rms
        link.fast_energy = f_rms

        fast_mask = (freqs >= 2.5) & (freqs <= 6.5)
        median_fast = float(np.median(spec[fast_mask]) + 1e-4) if np.any(fast_mask) else 1.0
        link.fan_score = f_peak / median_fast

        self._classify_link(link)

    def _classify_link(self, link: LinkState) -> None:
        thresh = float(self.store["settings"].get("motion_threshold", 1.8))
        b_thresh = float(self.store["settings"].get("breath_threshold", 0.40)) * 0.38
        pet_sens = float(self.store["settings"].get("pet_sensitivity", 1.0))

        if link.fan_score > 11.5 and link.walk_energy < b_thresh * 1.4 and link.static_smooth < thresh * 0.9:
            link.classification = "FAN_NOISE"
            return

        pet_dyn_lo = (thresh * 0.42) / max(0.4, pet_sens)
        if (
            link.dynamic_smooth >= pet_dyn_lo
            and link.static_smooth < 1.15
            and (link.fast_energy > max(0.11, link.walk_energy * 1.18) or (link.dynamic_smooth >= 1.05 and link.static_smooth >= 0.28))
        ):
            link.classification = "PET"
            return

        # Seated-aware moving promotion: high static mass (seated person at table) requires true walking,
        # not minor arm/iPad fidgets, while empty links react quickly to someone walking in.
        if link.static_smooth >= 1.5:
            move_din_req = min(2.35, max(thresh * 1.0, 0.14 * link.static_smooth + 1.30))
            if (
                link.dynamic_smooth >= move_din_req
                or (link.dynamic_smooth >= 1.55 and link.walk_energy >= 0.36 and (link.dynamic_smooth / (link.static_smooth + 1.0)) >= 0.25)
            ):
                link.classification = "PERSON_MOVING"
                return
        else:
            if link.dynamic_smooth >= thresh * 0.80 or (link.walk_energy >= max(0.24, b_thresh * 1.6) and link.dynamic_smooth >= thresh * 0.58):
                link.classification = "PERSON_MOVING"
                return

        if (
            link.static_smooth >= max(0.95, thresh * 0.60)
            or (link.breath_energy >= max(0.24, b_thresh * 1.40) and link.static_smooth >= 0.45 and link.breath_energy > link.fast_energy * 1.35 and link.rssi > -72.0)
        ):
            link.classification = "PERSON_STILL"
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

    def _ensure_grid_cache(self) -> Tuple[np.ndarray, np.ndarray]:
        rw = float(self.store["room"]["width_m"])
        rh = float(self.store["room"]["height_m"])
        nodes_cfg = self.store["nodes"]
        key = (
            rw,
            rh,
            tuple(
                (str(nid), round(float(nodes_cfg[str(nid)]["x"]), 3), round(float(nodes_cfg[str(nid)]["y"]), 3))
                for nid in (0, 1, 2, 3)
                if str(nid) in nodes_cfg
            ),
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
        for a in range(4):
            for b in range(a + 1, 4):
                p1, p2 = nodes_cfg.get(str(a)), nodes_cfg.get(str(b))
                if not p1 or not p2:
                    continue
                x1, y1 = float(p1["x"]), float(p1["y"])
                x2, y2 = float(p2["x"]), float(p2["y"])
                llen = math.hypot(x2 - x1, y2 - y1)
                if llen < 0.2:
                    continue
                d1 = np.sqrt((gx - x1) ** 2 + (gy - y1) ** 2)
                d2 = np.sqrt((gx - x2) ** 2 + (gy - y2) ** 2)
                excess = np.maximum(0.0, (d1 + d2) - llen)
                sigma = max(0.32, min(0.85, 0.14 * llen))
                self._edge_w_cache[(a, b)] = np.exp(-excess / sigma)
                self._edge_geom_cache[(a, b)] = (x1, y1, x2, y2, llen, sigma)

        self._grid_cache_key = key
        return gx, gy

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
                # Reject weak noise-floor readings (<-86 dBm) that push trilateration out to far walls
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
                # Regularize gently toward the strongest-RSSI node to break 2-node mirror ambiguity
                sx, sy, _, _ = obs[0]
                err += 0.06 * ((bgx - sx) ** 2 + (bgy - sy) ** 2)
                for nx, ny, dist, _ in obs:
                    w = 1.0 / (dist * dist + 0.6)
                    d_grid = np.sqrt((bgx - nx) ** 2 + (bgy - ny) ** 2)
                    err += w * (d_grid - dist) ** 2
                idx = np.unravel_index(int(np.argmin(err)), err.shape)
                raw_x = float(bgx[idx])
                raw_y = float(bgy[idx])

            # Smooth 2D BLE position with EMA so markers don't jitter across the floorplan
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
    # Coverage-Normalized 6-Edge RTI + Microwave Filter + 2D Kalman + ML + 24h Traffic
    # ========================================================================
    def _compute_rti_and_fusion(self, now: float) -> None:
        rw = float(self.store["room"]["width_m"])
        rh = float(self.store["room"]["height_m"])
        nodes_cfg = self.store["nodes"]
        thresh = float(self.store["settings"].get("motion_threshold", 1.8))
        pet_sens = float(self.store["settings"].get("pet_sensitivity", 1.0))

        gx, gy = self._ensure_grid_cache()

        active_links: List[LinkState] = [
            l for l in self.links.values() if (now - l.last_ts) < 5.0 and l.empty_baseline is not None
        ]

        # 1) SNR-weighted undirected edge fusion across all up-to-6 quadrilateral edges (9 directed links)
        edge_groups: Dict[Tuple[int, int], List[LinkState]] = {}
        for l in active_links:
            pair = (min(l.tx_node, l.rx_node), max(l.tx_node, l.rx_node))
            edge_groups.setdefault(pair, []).append(l)

        m_num = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        s_num = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        p_num = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        # Coverage denominator normalizes overlapping Fresnel ellipses at node vertices (eliminates corner clones!)
        w_den = np.full((GRID_H, GRID_W), 0.95, dtype=np.float32)

        edge_info: List[Dict[str, Any]] = []
        edge_metrics_ml: Dict[Tuple[int, int], Dict[str, float]] = {}
        classified_edges: List[Tuple[Tuple[int, int], str, float, float, float, float, float, float, float, float]] = []

        # Microwave / broadband 2.4 GHz interference detector counters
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

            # SNR weight per directed link: e.g. -52 dBm gets ~20x weight of noisy -84 dBm!
            snr_ws = np.array([math.exp(max(-35.0, min(20.0, l.rssi + 75.0)) / 9.0) for l in group], dtype=np.float64)
            snr_ws /= float(np.sum(snr_ws)) + 1e-9

            est_avg = float(sum(w * l.static_smooth for w, l in zip(snr_ws, group)))
            din_avg = float(sum(w * l.dynamic_smooth for w, l in zip(snr_ws, group)))
            br_avg = float(sum(w * l.breath_energy for w, l in zip(snr_ws, group)))
            wk_avg = float(sum(w * l.walk_energy for w, l in zip(snr_ws, group)))
            fs_avg = float(sum(w * l.fast_energy for w, l in zip(snr_ws, group)))
            pj_avg = float(sum(w * l.phase_jitter for w, l in zip(snr_ws, group)))
            pj_mean_raw = float(sum(l.phase_jitter for l in group) / len(group))
            edge_pjs.append(pj_mean_raw)

            edge_metrics_ml[(a_id, b_id)] = {
                "est": est_avg, "din": din_avg, "breath": br_avg,
                "walk": wk_avg, "fast": fs_avg, "pj": pj_avg,
            }

            if din_avg >= max(2.4, thresh * 1.35):
                edges_high_din += 1
            if pj_avg >= 0.72:
                edges_high_pj += 1

            classes = [l.classification for l in group]
            rpms = [l.breath_rpm for l in group if l.breath_rpm > 6.0]
            rpm = float(np.median(rpms)) if rpms else 0.0

            # Seated-aware edge moving classification
            if est_avg >= 1.5:
                move_din_req = min(2.35, max(thresh * 1.0, 0.14 * est_avg + 1.30))
                is_moving = (din_avg >= move_din_req) or (din_avg >= 1.55 and wk_avg >= 0.36 and (din_avg / (est_avg + 1.0)) >= 0.25)
            else:
                is_moving = (din_avg >= thresh * 0.80) or (din_avg >= thresh * 0.58 and wk_avg >= 0.24)

            # Bidirectional low-mass PET detector (bridges ~1-2s directional lag & rejects single-link C3 noise!)
            dins = [l.dynamic_smooth for l in group]
            eff_dins = [max(l.dynamic_smooth, l.recent_din_peak) for l in group]
            ests = [l.static_smooth for l in group]
            max_din = max(dins)
            is_pet = False
            if not is_moving and est_avg < 1.15:
                pet_scale = 1.0 / max(0.5, pet_sens)
                if len(group) >= 2:
                    if max_din >= 1.05 * pet_scale and min(eff_dins) >= 0.50 * pet_scale and max(ests) >= 0.30:
                        is_pet = True
                elif din_avg >= 0.90 * pet_scale and fs_avg > max(0.12, wk_avg * 1.20):
                    is_pet = True

            is_still = (not is_moving) and (not is_pet) and (
                est_avg >= max(0.95, thresh * 0.60)
                or (br_avg >= 0.24 and est_avg >= 0.45 and br_avg > fs_avg * 1.35)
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
            # Suppress distant human-motion sidelobe pet alerts when >=3 edges are strongly moving
            if edge_cls == "PET" and n_moving_edges >= 3:
                edge_cls = "EMPTY"

            pair = (a_id, b_id)
            weight = edge_w_map.get(pair)
            if weight is None:
                continue
            active_pairs_this_tick.append(pair)

            # Empty edges naturally dilute overlapping corners in w_den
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

            edge_info.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "cls": edge_cls, "rpm": rpm, "est": est_avg})

        # 2) Run Block 2 ML recorder & live scene inference
        ble_nearby_cnt = sum(1 for d in self.ble_devices.values() if d.est_dist_m is not None and d.est_dist_m < 6.0)
        self.ml.tick(edge_metrics_ml, ble_nearby_cnt, now)

        # 3) Broadband 2.4 GHz RF Interference (Microwave) detector
        # Requires true broadband phase-jitter spike across >=4 edges + high din across >=80% edges sustained >=0.3s
        n_edges = len(edge_groups)
        frac_din = (edges_high_din / n_edges) if n_edges > 0 else 0.0
        frac_pj = (edges_high_pj / n_edges) if n_edges > 0 else 0.0
        med_pj = float(np.median(edge_pjs)) if edge_pjs else 0.0
        ml_micro = (self.ml.pred_label == "microwave" and self.ml.pred_confidence >= 0.65)
        self.rf_interference_score = round(min(1.0, frac_din * 0.45 + frac_pj * 0.55), 2)
        if (n_edges >= 4 and frac_din >= 0.80 and edges_high_pj >= 4 and med_pj >= 0.55) or ml_micro:
            self._rf_int_streak += 1
            if self._rf_int_streak >= 3 or ml_micro:
                self.rf_interference = True
                self.rf_interference_until = now + 3.0
        else:
            self._rf_int_streak = 0
            if now > self.rf_interference_until:
                self.rf_interference = False

        # 4) Coverage-normalized RTI fields
        m_net = m_num / w_den
        s_net = s_num / w_den
        p_net = p_num / w_den

        self.motion_map = 0.35 * self.motion_map + 0.65 * m_net
        self.still_map = 0.55 * self.still_map + 0.45 * s_net
        self.pet_map = 0.25 * self.pet_map + 0.75 * p_net

        # Unified human presence field & clean smooth heatmaps (single cutoff; no double-gamma dimming)
        human_map = np.maximum(self.motion_map, self.still_map) + 0.20 * np.minimum(self.motion_map, self.still_map)
        vis_field = np.maximum(human_map, self.pet_map)
        vis_clean = np.maximum(0.0, vis_field - 0.16)
        peak_vis = max(0.75, float(np.max(vis_clean)))
        vis_sharp = np.power(np.clip(vis_clean / peak_vis, 0.0, 1.0), 1.15)
        self.heatmap = 0.40 * self.heatmap + 0.60 * vis_sharp

        # Motion-only heatmap: responsive to real walking without crushing mid-range movement
        m_clean = np.maximum(0.0, self.motion_map - 0.18)
        peak_m = max(0.65, float(np.max(m_clean)))
        m_sharp = np.power(np.clip(m_clean / peak_m, 0.0, 1.0), 1.15)
        self.motion_heatmap = 0.35 * self.motion_heatmap + 0.65 * m_sharp

        # 5) Predict existing Kalman tracks forward
        for tr in self.tracks.values():
            tr.predict(now, rw, rh)

        # 6) Extract targets via iterative CLEAN Deconvolution (explain-and-subtract per edge)
        # Eliminates opposite-endpoint double counting (e.g. walking N2<->N3 spawning clones on both N2 and N3!)
        detections: List[Tuple[float, float, str, float, float]] = []
        if not self.rf_interference:
            rem_m = {pair: self._edge_ema_m.get(pair, 0.0) for pair in active_pairs_this_tick}
            rem_s = {pair: self._edge_ema_s.get(pair, 0.0) for pair in active_pairs_this_tick}

            for it in range(4):
                cm_num = np.zeros((GRID_H, GRID_W), dtype=np.float32)
                cs_num = np.zeros((GRID_H, GRID_W), dtype=np.float32)
                for pair in active_pairs_this_tick:
                    if rem_m[pair] > 0.05:
                        cm_num += edge_w_map[pair] * rem_m[pair]
                    if rem_s[pair] > 0.05:
                        cs_num += edge_w_map[pair] * rem_s[pair]
                cm_field = cm_num / w_den
                cs_field = cs_num / w_den
                # Prioritize real active motion (1.25x) so a walking person is never hijacked by a static offset
                ch_field = np.maximum(cm_field * 1.25, cs_field) + 0.15 * np.minimum(cm_field, cs_field)

                peak_val = float(np.max(ch_field))
                min_req = 0.36 if it == 0 else 0.38
                if peak_val < min_req:
                    break

                flat_idx = int(np.argmax(ch_field))
                r, c = divmod(flat_idx, GRID_W)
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

                # Consume RF edges passing through this target so the far endpoint cannot spawn a duplicate
                full_cut = 0.28 if is_mov_det else 0.36
                part_cut = 0.14 if is_mov_det else 0.16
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
                            if e["rpm"] > 6.0 and math.hypot(px - 0.5 * (e["x1"] + e["x2"]), py - 0.5 * (e["y1"] + e["y2"])) < 4.0
                        ]
                        rpm = round(float(np.median(near_rpms)), 1) if near_rpms else 0.0
                        detections.append((px, py, "PERSON_STILL", min(1.0, peak_val / 1.1), rpm))

            for px, py, val, _ri, _ci in self._extract_peaks(self.pet_map, gx, gy, min_val=0.22, min_sep_m=1.8, max_peaks=2):
                if any(math.hypot(px - dx, py - dy) < 1.60 for dx, dy, _, _, _ in detections):
                    continue
                detections.append((px, py, "PET", min(1.0, val / 0.85), 0.0))

            # Known BLE devices (person or pet collar)
            known_cfg = self.store.get("known_ble", {})
            for mac, dev in self.ble_devices.items():
                if mac not in known_cfg or dev.est_x is None or dev.est_y is None:
                    continue
                if dev.est_dist_m is not None and dev.est_dist_m > 6.0:
                    continue
                kb = known_cfg[mac]
                ble_kind = "PET" if kb.get("kind") == "pet" else "PERSON_STILL"
                if not any(math.hypot(dev.est_x - dx, dev.est_y - dy) < 1.8 for dx, dy, _, _, _ in detections):
                    detections.append((dev.est_x, dev.est_y, ble_kind, 0.55, 0.0))

        # 7) Two-pass Track Association (prevents spawning a clone when walking across a 3.6m node corridor!)
        used_tracks = set()
        matched_det_indices = set()
        has_moving_det = any(k == "PERSON_MOVING" for _, _, k, _, _ in detections)
        still_req_hits = 12 if has_moving_det else 4  # Suppress 0.5-0.8s static walking-wake behind a mover

        # Pass 1: Tight spatial match (< 2.4 m)
        for idx, (px, py, kind, conf, rpm) in enumerate(detections):
            best_tid = None
            best_d = 2.4
            for tid, tr in self.tracks.items():
                if tid in used_tracks:
                    continue
                if (tr.kind == "PET") != (kind == "PET"):
                    continue
                d = math.hypot(px - tr.x, py - tr.y)
                if d < best_d:
                    best_d = d
                    best_tid = tid
            if best_tid is not None:
                tr = self.tracks[best_tid]
                tr.kind = kind
                tr.update(px, py, now, rw, rh, still_req_hits=still_req_hits)
                tr.confidence = round(conf, 2)
                tr.zone = self._lookup_zone(tr.x, tr.y)
                tr.breath_rpm = rpm if rpm > 0 else tr.breath_rpm
                tr.ble_name = self._match_known_ble(tr.x, tr.y)
                used_tracks.add(best_tid)
                matched_det_indices.add(idx)

        # Pass 2: Corridor handover (< 4.4 m) for any still-unmatched detection & track (e.g. N2 <-> N3!)
        for idx, (px, py, kind, conf, rpm) in enumerate(detections):
            if idx in matched_det_indices:
                continue
            best_tid = None
            best_d = 4.4 if kind != "PET" else 2.6
            for tid, tr in self.tracks.items():
                if tid in used_tracks:
                    continue
                if (tr.kind == "PET") != (kind == "PET"):
                    continue
                d = math.hypot(px - tr.x, py - tr.y)
                if d < best_d:
                    best_d = d
                    best_tid = tid

            if best_tid is not None:
                tr = self.tracks[best_tid]
                tr.kind = kind
                tr.update(px, py, now, rw, rh, still_req_hits=still_req_hits)
                tr.confidence = round(conf, 2)
                tr.zone = self._lookup_zone(tr.x, tr.y)
                tr.breath_rpm = rpm if rpm > 0 else tr.breath_rpm
                tr.ble_name = self._match_known_ble(tr.x, tr.y)
                used_tracks.add(best_tid)
            else:
                tid = self._next_track_id
                self._next_track_id += 1
                tr = TrackedTarget(
                    track_id=tid,
                    x=round(px, 2),
                    y=round(py, 2),
                    kind=kind,
                    confidence=round(conf, 2),
                    zone=self._lookup_zone(px, py),
                    breath_rpm=rpm,
                    ble_name=self._match_known_ble(px, py),
                    hits=1,
                    confirmed=False,
                    last_seen=now,
                    last_pred_ts=now,
                )
                tr.trail.append({"x": tr.x, "y": tr.y})
                self.tracks[tid] = tr
                used_tracks.add(tid)

        # Smart track expiry: if excess stale tracks outnumber current detections, drop them fast (0.45s)
        # so an old track at N2 never ghosts alongside the new track at N3!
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
        # Gentle 24h exponential decay (at 10 Hz, 0.999992^864000 ~= 0.5 per ~24h)
        self.traffic_map *= 0.99999
        confirmed_tracks = [t for t in self.tracks.values() if t.confirmed]
        if not self.rf_interference:
            for tr in confirmed_tracks:
                g_tr = np.exp(-((gx - tr.x) ** 2 + (gy - tr.y) ** 2) / 0.45)
                self.traffic_map += g_tr * (0.04 if tr.kind == "PERSON_MOVING" else 0.015)
        if now - self._last_traffic_save > 60.0:
            self._last_traffic_save = now
            save_traffic_grid({"ts": round(now, 1), "grid": np.round(self.traffic_map, 3).tolist()})

        # Persist auto-calibrated baselines if dirty, and periodically refresh EMPTY links so restarts stay accurate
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
        rpms = [l.breath_rpm for l in active_links if l.breath_rpm > 6.0]
        self.global_breath_rpm = round(float(np.median(rpms)), 1) if rpms else 0.0

        if self.rf_interference:
            self.global_class = "RF_INTERFERENCE"
            self.global_label = "2.4 GHz RF INTERFERENCE (Microwave / broadband noise) — Tracking paused"
            self.unknown_presence = False
            return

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
            # Use stronger direction (less asymmetric TX attenuation)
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
        self._sim_phase += 0.05
        rw = float(self.store["room"]["width_m"])
        rh = float(self.store["room"]["height_m"])

        entities = []
        if self._sim_mode == "multi":
            entities = [
                ("PERSON_MOVING", rw * 0.28 + math.cos(self._sim_phase * 0.5) * 1.1, rh * 0.45 + math.sin(self._sim_phase * 0.5) * 1.0),
                ("PERSON_STILL", rw * 0.72, rh * 0.28),
                ("PET", rw * 0.55 + math.sin(self._sim_phase * 1.1) * 1.2, rh * 0.68),
            ]
        elif self._sim_mode == "walking":
            entities = [("PERSON_MOVING", rw * 0.5 + math.cos(self._sim_phase * 0.35) * (rw * 0.25), rh * 0.5 + math.sin(self._sim_phase * 0.5) * (rh * 0.25))]
        elif self._sim_mode == "breathing":
            entities = [("PERSON_STILL", rw * 0.35, rh * 0.55)]
        elif self._sim_mode == "pet":
            entities = [("PET", rw * 0.6 + math.cos(self._sim_phase * 0.9) * 1.5, rh * 0.55)]

        nodes_cfg = self.store["nodes"]
        pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (2, 1), (2, 3), (3, 2), (1, 3), (3, 1)]
        for nid, chip in [(1, 1), (2, 1), (3, 2)]:
            nr = self.nodes.get(nid)
            if nr is None or nr.simulated or (now - nr.last_seen > 5.0):
                self._update_node_seen(nid, chip, 6, now, simulated=True)

        base_curve = 24.0 + 4.0 * np.sin(np.linspace(0, 3.14, NUM_SUBCARRIERS))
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
            for kind, ex, ey in entities:
                d1 = math.hypot(ex - p1["x"], ey - p1["y"])
                d2 = math.hypot(ex - p2["x"], ey - p2["y"])
                prox = math.exp(-max(0.0, d1 + d2 - llen) / 0.85)
                if kind == "PERSON_MOVING":
                    wave += prox * (3.5 + 3.2 * math.sin(self._sim_phase * 2.0 + tx))
                elif kind == "PERSON_STILL":
                    wave += prox * (2.6 + 0.9 * math.sin(self._sim_phase * 0.55))
                elif kind == "PET":
                    wave += prox * (1.2 + 1.6 * math.sin(self._sim_phase * 6.8))
            subs = np.clip(base_curve + wave, 1.0, 255.0).astype(np.float32)
            self._process_csi_sample(
                tx_node=tx, rx_node=rx, rssi=-42.0 - 10.0 * math.log10(llen),
                noise=-95.0, seq=int(now * 20) & 0xFFFF, amp_mean=float(np.mean(subs)),
                amp_std=float(np.std(subs)), phase_jitter=0.45, channel=6, subs=subs, now=now,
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
