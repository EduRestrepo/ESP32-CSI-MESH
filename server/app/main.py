import asyncio
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.engine import CsiMeshEngine
from app.storage import load_store, save_store

UDP_PORT = int(os.environ.get("UDP_PORT", "5555"))
MQTT_HOST = os.environ.get("MQTT_HOST", "").strip()
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
MQTT_USER = os.environ.get("MQTT_USER", "").strip()
MQTT_PASS = os.environ.get("MQTT_PASS", "").strip()
MQTT_PREFIX = os.environ.get("MQTT_TOPIC_PREFIX", "esp32_csi_mesh").strip()

STATIC_DIR = Path(__file__).parent / "static"

store = load_store()
engine = CsiMeshEngine(store)
ws_clients: Set[WebSocket] = set()
mqtt_client = None


class UdpServerProtocol(asyncio.DatagramProtocol):
    def datagram_received(self, data: bytes, addr):
        try:
            engine.ingest_udp(data)
        except Exception:
            pass


def publish_ha_discovery(client) -> None:
    """Publishes Home Assistant MQTT Auto-Discovery configs for all radar entities."""
    device = {
        "identifiers": ["esp32_csi_mesh_radar"],
        "name": "ESP32-CSI Mesh Radar",
        "manufacturer": "Eduardo Restrepo (ESP32-CSI Mesh)",
        "model": "2x ESP32-S3 + 1x ESP32-C3 RF Tomography",
    }
    state_topic = f"{MQTT_PREFIX}/state"

    binary_sensors = [
        ("presence", "CSI Presence", "{{ 'ON' if value_json.presence else 'OFF' }}", "occupancy"),
        ("unknown_presence", "CSI Unknown Presence", "{{ 'ON' if value_json.unknown_presence else 'OFF' }}", "motion"),
        ("rf_interference", "CSI 2.4GHz RF Interference", "{{ 'ON' if value_json.rf_interference else 'OFF' }}", "problem"),
    ]
    for uid, name, tpl, dev_cls in binary_sensors:
        cfg = {
            "name": name,
            "unique_id": f"{MQTT_PREFIX}_{uid}",
            "state_topic": state_topic,
            "value_template": tpl,
            "device_class": dev_cls,
            "device": device,
        }
        client.publish(f"homeassistant/binary_sensor/{MQTT_PREFIX}_{uid}/config", json.dumps(cfg), retain=True)

    sensors = [
        ("people_moving", "CSI People Moving", "{{ value_json.people_moving }}", "people", "mdi:walk"),
        ("people_still", "CSI People Still", "{{ value_json.people_still }}", "people", "mdi:seat"),
        ("pets", "CSI Pets Detected", "{{ value_json.pets }}", "pets", "mdi:paw"),
        ("breath_rpm", "CSI Breathing Rate", "{{ value_json.breath_rpm }}", "rpm", "mdi:lungs"),
        ("ml_scene", "CSI ML Scene", "{{ value_json.ml_scene }}", None, "mdi:brain"),
        ("ble_known", "CSI Known BLE Nearby", "{{ value_json.ble_known }}", None, "mdi:bluetooth"),
        ("active_links", "CSI Active RF Links", "{{ value_json.active_links }}", "links", "mdi:wifi-strength-4"),
    ]
    for uid, name, tpl, unit, icon in sensors:
        cfg = {
            "name": name,
            "unique_id": f"{MQTT_PREFIX}_{uid}",
            "state_topic": state_topic,
            "value_template": tpl,
            "icon": icon,
            "device": device,
        }
        if unit:
            cfg["unit_of_measurement"] = unit
        client.publish(f"homeassistant/sensor/{MQTT_PREFIX}_{uid}/config", json.dumps(cfg), retain=True)


def init_mqtt() -> None:
    global mqtt_client
    if not MQTT_HOST:
        return
    try:
        import paho.mqtt.client as mqtt

        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="esp32-csi-mesh-server")
        if MQTT_USER:
            c.username_pw_set(MQTT_USER, MQTT_PASS)

        def on_connect(client, userdata, flags, rc, props=None):
            print(f"[MQTT] Connected to {MQTT_HOST}:{MQTT_PORT} (rc={rc}), publishing HA Auto-Discovery")
            publish_ha_discovery(client)

        c.on_connect = on_connect
        c.connect_async(MQTT_HOST, MQTT_PORT, keepalive=60)
        c.loop_start()
        mqtt_client = c
    except Exception as e:
        print(f"[MQTT] Disabled due to error: {e}")


app = FastAPI(title="ESP32-CSI Mesh + BLE RF Tomography + ML")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.on_event("startup")
async def on_startup():
    loop = asyncio.get_running_loop()
    await loop.create_datagram_endpoint(lambda: UdpServerProtocol(), local_addr=("0.0.0.0", UDP_PORT))
    print(f"[UDP] Listening for ESP32-CSI binary telemetry on 0.0.0.0:{UDP_PORT}")
    init_mqtt()
    asyncio.create_task(broadcast_loop())


async def broadcast_loop():
    mqtt_tick = 0
    while True:
        try:
            if engine.sim_enabled:
                engine.tick_simulator()
            snap = engine.step_and_snapshot()
            payload = json.dumps(snap, separators=(",", ":"))

            dead = []
            for ws in list(ws_clients):
                try:
                    await ws.send_text(payload)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                ws_clients.discard(ws)

            mqtt_tick += 1
            if mqtt_client is not None and mqtt_tick % 10 == 0:
                mqtt_client.publish(f"{MQTT_PREFIX}/state", json.dumps(engine.ha_payload(snap)), retain=True)
        except Exception as e:
            print(f"[LOOP] Error: {e}")

        await asyncio.sleep(0.10)


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/state")
async def get_state():
    return JSONResponse(engine.step_and_snapshot())


@app.get("/api/ha")
async def get_ha_sensors():
    """Zero-broker Home Assistant REST sensor endpoint."""
    snap = engine.step_and_snapshot()
    return JSONResponse(engine.ha_payload(snap))


class RecalReq(BaseModel):
    smart_wait: bool = True


@app.post("/api/recalibrate")
async def post_recalibrate(req: Optional[RecalReq] = None):
    smart = req.smart_wait if req is not None else True
    return engine.recalibrate(smart_wait=smart)


@app.post("/api/nodes/auto-layout")
async def post_auto_layout():
    res = engine.auto_layout_nodes()
    if res.get("ok"):
        save_store(store)
    return res


@app.post("/api/traffic/clear")
async def post_clear_traffic():
    engine.clear_traffic_map()
    return {"ok": True}


class FloorplanUpdate(BaseModel):
    room: Dict[str, Any] | None = None
    nodes: Dict[str, Any] | None = None
    walls: List[Dict[str, Any]] | None = None
    zones: List[Dict[str, Any]] | None = None
    settings: Dict[str, Any] | None = None


@app.post("/api/floorplan")
async def update_floorplan(body: FloorplanUpdate):
    if body.room is not None:
        store["room"].update(body.room)
    if body.nodes is not None:
        for k, v in body.nodes.items():
            if k in store["nodes"]:
                store["nodes"][k].update(v)
            else:
                store["nodes"][k] = v
    if body.walls is not None:
        store["walls"] = body.walls
    if body.zones is not None:
        store["zones"] = body.zones
    if body.settings is not None:
        store["settings"].update(body.settings)
    save_store(store)
    return {"ok": True}


class AttenuationCaptureReq(BaseModel):
    x: float
    y: float
    scanner_node: int = 3


@app.post("/api/attenuation/capture")
async def capture_attenuation(req: AttenuationCaptureReq):
    pt = engine.capture_attenuation_point(req.x, req.y, req.scanner_node)
    save_store(store)
    return {"ok": True, "point": pt}


@app.post("/api/attenuation/clear")
async def clear_attenuation():
    store["attenuation_points"] = []
    save_store(store)
    return {"ok": True}


class BleTagReq(BaseModel):
    mac: str
    name: str
    kind: str = "person"


@app.post("/api/ble/tag")
async def tag_ble(req: BleTagReq):
    mac = req.mac.upper().strip()
    if req.name.strip():
        store.setdefault("known_ble", {})[mac] = {"name": req.name.strip(), "kind": req.kind}
    else:
        store.setdefault("known_ble", {}).pop(mac, None)
    save_store(store)
    return {"ok": True}


# ============================================================================
# Block 2: ML Recorder & RandomForest Trainer Endpoints
# ============================================================================
class MlRecordReq(BaseModel):
    label: str
    duration_s: float = 15.0


@app.post("/api/ml/record")
async def ml_record(req: MlRecordReq):
    return engine.ml.start_recording(req.label, req.duration_s)


@app.post("/api/ml/stop")
async def ml_stop():
    engine.ml.stop_recording()
    return {"ok": True}


@app.post("/api/ml/train")
async def ml_train():
    return engine.ml.train()


class MlClearReq(BaseModel):
    label: Optional[str] = None


@app.post("/api/ml/clear")
async def ml_clear(req: Optional[MlClearReq] = None):
    lbl = req.label if req else None
    return engine.ml.clear_dataset(lbl)


class SimReq(BaseModel):
    enabled: bool
    mode: str = "multi"


@app.post("/api/sim")
async def set_sim(req: SimReq):
    engine.sim_enabled = req.enabled
    engine._sim_mode = req.mode
    if not req.enabled:
        for nid in list(engine.nodes.keys()):
            if engine.nodes[nid].simulated:
                del engine.nodes[nid]
    return {"ok": True, "enabled": engine.sim_enabled, "mode": engine._sim_mode}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    ws_clients.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        ws_clients.discard(ws)
    except Exception:
        ws_clients.discard(ws)
