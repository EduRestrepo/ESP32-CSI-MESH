# ESP32-CSI Mesh + BLE: 2D RF Tomography & Presence Radar

A multi-node **Wi-Fi Channel State Information (CSI)** + **Bluetooth Low Energy (BLE)** sensing platform built for a 3-node ESP32 mesh (2× **ESP32-S3 DevKitC-1** + 1× **ESP32-C3 Mini**) paired with a real-time **Dockerized RF Tomography & Signal Processing Server**.

It transforms three inexpensive ESP32 boards + your existing Wi-Fi router into a device-free indoor radar capable of presence detection, respiration monitoring, pet tracking, BLE trilateration, and Home Assistant integration.

---

## Current Project Status

| Component | Status | Notes |
| :--- | :--- | :--- |
| **Firmware (`esp32s3_master`, `esp32s3_node2`, `esp32c3_node3`)** | ✅ **Implemented & Built** | Unified Arduino/ESP-IDF codebase (`src/main.cpp`) with `min_spiffs.csv` dual-OTA partitions (`2 × 1.9 MB`). |
| **TDMA 9-Link CSI Mesh (`25 Hz`)** | ✅ **Active in Firmware** | `40 ms` TDMA cycle (`+12 ms` Node 2, `+24 ms` Node 3) + `45 ms` router ping (`0→1`) + passive router BSSID capture (`0→2`, `0→3`). |
| **Staggered BLE Scanner (`NimBLE`)** | ✅ **Active in Firmware** | `320 ms` passive scan every `4.5 s`, staggered by `NODE_ID`, with Apple Continuity rotating-MAC clustering on server. |
| **Wireless OTA (Master + Satellites)** | ✅ **Implemented** | ArduinoOTA + Web OTA on Master (`:80`), plus ESP-NOW `MSG_ENTER_OTA` wake-up with `180 s` auto-return timeout on satellites. |
| **Docker Tomography Server (`:8095` / `:5555/udp`)** | ✅ **Code Complete** | FastAPI + NumPy RTI, FFT, Kalman tracker, 42-feature `RandomForest` scene classifier, WebSocket UI, and Home Assistant MQTT/REST. |
| **Calibrated Runtime Data (local)** | ✅ **9-Link Baseline Ready** | Local floorplan (4 nodes, 3 walls), 9-link baseline (`0→1..3`, `1↔2`, `1↔3`, `2↔3`), and labeled ML dataset verified in `server/data/` (gitignored). |

---

## Architecture & Interaction Diagrams

### 1. System Topology (9 Directed RF Links + Docker Engine)

```mermaid
flowchart TB
    R["📡 Wi-Fi Router<br/>Node 0 (BSSID)"]

    subgraph MESH["Wi-Fi CSI + ESP-NOW TDMA Mesh (25 Hz / 40 ms)"]
        direction LR
        N2["🛰️ Node 2: ESP32-S3<br/>Satellite (CSI + BLE)"]
        N1["🧠 Node 1: ESP32-S3<br/>Master + UDP Bridge + Web/OTA"]
        N3["🛰️ Node 3: ESP32-C3 Mini<br/>Satellite + BLE + RF Scanner"]
    end

    R -- "Link 0→1 (Ping 45 ms)" --> N1
    R -. "Link 0→2 (Passive BSSID)" .-> N2
    R -. "Link 0→3 (Passive BSSID)" .-> N3
    N1 <-- "Links 1↔2 (ESP-NOW)" --> N2
    N1 <-- "Links 1↔3 (ESP-NOW)" --> N3
    N2 <-- "Links 2↔3 (ESP-NOW)" --> N3

    subgraph SERVER["🐳 Docker Server (FastAPI + NumPy)"]
        direction TB
        UDP["UDP Ingest :5555<br/>0x10 CSI · 0x11 BLE · 0x12 Heartbeat"]
        ENG["Signal Engine<br/>Fresnel RTI · CLEAN · Kalman · FFT · RandomForest"]
        UI["WebSocket Dashboard :8095<br/>2D Heatmap · ML Recorder · RF Wall Mapper"]
        HA["Home Assistant Bridge<br/>MQTT Auto-Discovery & GET /api/ha"]
        UDP --> ENG --> UI
        ENG --> HA
    end

    N1 -- "Binary UDP :5555" --> UDP
```

### 2. TDMA `40 ms` Cycle & Binary Telemetry Flow

```mermaid
sequenceDiagram
    autonumber
    participant R as 📡 Router (N0)
    participant N1 as 🧠 Node 1 Master (S3)
    participant N2 as 🛰️ Node 2 (S3)
    participant N3 as 🛰️ Node 3 (C3)
    participant S as 🐳 Docker Server (:5555/udp)

    Note over N1,N3: Every 40 ms (25 Hz) — Staggered slots avoid ESP-NOW collisions
    N1->>N2: t=0 ms · MSG_BEACON (28 B, channel + router_bssid)
    N1->>N3: t=0 ms · MSG_BEACON (triggers hardware CSI 1→2 & 1→3)

    Note over N2: Slot +12 ms
    N2-->>N1: MSG_PULSE_REPORT (160 B: links 0→2, 1→2, 3→2 + 4 BLE)
    N2-->>N3: Triggers hardware CSI 2→3

    Note over N3: Slot +24 ms
    N3-->>N1: MSG_PULSE_REPORT (160 B: links 0→3, 1→3, 2→3 + 4 BLE)
    N3-->>N2: Triggers hardware CSI 3→2

    R-->>N1: Ping reply every 45 ms (CSI link 0→1)
    N1->>S: UDP_CSI_LINK (58 B) · UDP_BLE_BATCH (106 B) · UDP_NODE_HEART (29 B)
```

### 3. Satellite State Machine & On-Demand OTA Wake-Up

```mermaid
stateDiagram-v2
    [*] --> ChannelHop: Boot (ESP-NOW mode)
    ChannelHop --> MeshCSI: Master beacon locked (ch 1-13)
    MeshCSI --> ChannelHop: Beacon lost > 3000 ms (dwell 220 ms/ch)
    MeshCSI --> BleWindow: Every 4500 ms (staggered by NODE_ID)
    BleWindow --> MeshCSI: 320 ms passive NimBLE scan done
    MeshCSI --> WifiOTA: MSG_ENTER_OTA or BOOT pin held
    WifiOTA --> MeshCSI: Flash complete or 180 s timeout (auto-reboot)
```

---

## Firmware Capabilities (`firmware/src/main.cpp`)

- **Promiscuous Hardware CSI Capture (`wifi_csi_info_t`):** Extracts **32 uniformly sampled OFDM subcarrier amplitudes**, RSSI, noise floor, multipath spread (`amp_std_x10`), and differential phase jitter (`phase_jitter_x100`) on MGMT + DATA frames.
- **Full 9-Link Mesh Coverage:**
  - `0→1`: Active lightweight ICMP/gateway ping every `45 ms` on Master.
  - `0→2`, `0→3`: Passive capture of Router BSSID frames by Satellites (shared inside `MSG_BEACON`).
  - `1↔2`, `1↔3`, `2↔3`: Bidirectional peer-to-peer CSI from every TDMA `MSG_BEACON` and `MSG_PULSE_REPORT`.
- **Compact Binary Protocol (`include/protocol.h`):** Fixed packed structs (`PROTO_MAGIC = 0xC51E`) fitting comfortably inside ESP-NOW's 250-byte frame limit (`28 B` beacon, `160 B` pulse report, `104 B` OTA trigger) and forwarded to Docker via `58 B` / `106 B` / `29 B` UDP datagrams.
- **Coexistence-Safe BLE Scanning (`NimBLE-Arduino`):** Non-blocking passive BLE scans (`320 ms` every `4.5 s`), staggered by `NODE_ID` so at least two nodes remain dedicated to CSI at all times. Captures MAC, RSSI, address type, TX power, and Bluetooth SIG company ID.
- **Master Local Web UI & NVS Configuration (`src/web_master.h`):** Built-in web portal on port `:80` (`http://esp32-csi-master.local`) backed by `Preferences` (NVS) for runtime Wi-Fi/server IP configuration, live node health, and 1-click satellite OTA wake-up.
- **Dual-Mode Wireless OTA:** Master stays permanently reachable on Wi-Fi STA (`esp32-csi-master.local`); Satellites stay in pure ESP-NOW for CSI stability and join Wi-Fi STA (`esp32-csi-node2.local`, `esp32-csi-node3.local`) on demand for `180 s` when triggered via `MSG_ENTER_OTA` or the physical BOOT button (`GPIO0` on S3, `GPIO9` on C3).

---

## Server & Signal Processing Capabilities (`server/app/`)

- **9-Link / 6-Edge 2D Radio Tomographic Imaging (RTI):** Cached Fresnel weight matrices, SNR-weighted edge fusion, **iterative CLEAN edge-deconvolution** (eliminates opposite-endpoint double counting), and a **2D Constant-Velocity Kalman Filter** with corridor handover and birth hysteresis.
- **Spectral FFT + Trainable `RandomForest` Classifier (`ml_classifier.py`):** Record 15-second labeled scenes directly from the dashboard (`Empty room`, `1 Person still`, `Person walking`, `Multiple people`, `Pet (cat / dog)`, `Microwave`) using 42 RF/spectral features.
- **Seated-Aware Presence, Pet Detection & Auto-Healer:** Separates calm seated people (with breathing rate in RPM) from walking motion, detects low-mass bidirectional pet crossings, and gradually absorbs static environment shifts (moved chairs, opened doors).
- **2.4 GHz Interference (Microwave) Guard:** Detects sustained broadband phase-jitter spikes across the mesh and pauses tracking to prevent phantom targets.
- **Multi-Node BLE 2D Trilateration:** Clusters rotating Apple Continuity MACs and tags known BLE beacons on the 2D floorplan.
- **24-Hour Traffic Heatmap & Portable RF Wall Scanner:** Visualizes daily indoor activity patterns (`traffic_24h.json`) and lets you walk with Node 3 (ESP32-C3) to map excess wall path-loss (dB).

---

## Hardware & PlatformIO Environments

| Role | Board | PlatformIO Env | Chip Code | Boot Pin | Responsibilities |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Node 1 (Master)** | ESP32-S3 DevKitC-1 | `esp32s3_master` | `1` | `GPIO0` | Wi-Fi STA + Fallback AP, TDMA beacon, Router ping (`0→1`), UDP bridge, Web UI & OTA |
| **Node 2 (Satellite)** | ESP32-S3 DevKitC-1 | `esp32s3_node2` | `1` | `GPIO0` | ESP-NOW CSI (`0→2`, `1→2`, `3→2`), BLE scanner, on-demand OTA |
| **Node 3 (Satellite / Scanner)** | ESP32-C3 Mini | `esp32c3_node3` | `2` | `GPIO9` | ESP-NOW CSI (`0→3`, `1→3`, `2→3`), BLE scanner, portable RF scanner, on-demand OTA |
| **Processing Server** | Linux / Docker host | `docker-compose.yml` | — | — | UDP ingest (`5555/udp`), RTI + FFT + ML + BLE fusion, WebSocket UI (`8095/tcp`) |

---

## Repository Structure

```text
ESP32-CSI-MESH/
├── README.md
├── LICENSE
├── .gitignore
├── docker-compose.yml
├── firmware/
│   ├── platformio.ini              # Unified build envs (USB + OTA) for S3 & C3
│   ├── flash.sh                    # Dockerized PlatformIO build/upload/OTA helper
│   ├── include/
│   │   ├── config.h                # Timing, TDMA, BLE & channel parameters
│   │   ├── protocol.h              # Packed binary ESP-NOW & UDP structs (0xC51E)
│   │   └── secrets.example.h       # Template -> copy to secrets.h (gitignored)
│   └── src/
│       ├── main.cpp                # Unified Master + Satellite firmware
│       └── web_master.h            # Master local Web UI & OTA manager
└── server/
    ├── Dockerfile
    ├── requirements.txt
    └── app/
        ├── main.py                 # FastAPI, WebSocket, UDP receiver, REST & MQTT
        ├── engine.py               # Coverage-normalized RTI, FFT, Kalman & BLE fusion
        ├── ml_classifier.py        # 42-feature RandomForest live scene classifier
        ├── storage.py              # Floorplan, walls, baseline & 24h traffic persistence
        └── static/index.html       # Responsive 2D Floorplan, ML & Spectrum UI
```

---

## Quick Start

### 1. Configure Wi-Fi & Server Credentials
```bash
cp firmware/include/secrets.example.h firmware/include/secrets.h
# Edit firmware/include/secrets.h with your SSID, password, OTA password & Server IP
```
*(Note: `firmware/include/secrets.h` is gitignored so credentials are never committed.)*

### 2. Start the RF Tomography Server (Docker)
```bash
docker compose up -d --build
```
- **2D Radar Dashboard:** `http://<SERVER_IP>:8095`
- **UDP Telemetry Port:** `5555/udp`

### 3. Build & Flash the 3 ESP32 Nodes (First-Time USB Flash)
```bash
cd firmware

# Compile all 3 firmware images
./flash.sh build all

# 1) Connect Node 1 (ESP32-S3 DevKitC — Master)
./flash.sh upload esp32s3_master /dev/ttyACM0

# 2) Disconnect Node 1, connect Node 2 (ESP32-S3 DevKitC — Satellite)
./flash.sh upload esp32s3_node2 /dev/ttyACM0

# 3) Disconnect Node 2, connect Node 3 (ESP32-C3 Mini — Satellite)
./flash.sh upload esp32c3_node3 /dev/ttyACM0
```

### 4. Placement & Calibration
1. Place the 3 nodes roughly in a **triangle** around the room or hallway (1–1.5 m height, clear of metal surfaces).
2. Open `http://<SERVER_IP>:8095`, switch to **"Move nodes"** mode, and drag `N0` (Router), `N1`, `N2`, `N3` to their real coordinates.
3. Use **"Draw walls"** to sketch your room layout.
4. Click **"Recalibrate baseline"** while the room is empty (~1 second).
5. *(Optional)* Switch to **"RF Obstacle Scanner"** mode, carry **Node 3 (ESP32-C3 Mini)** on a power bank, and click your position on the map behind walls/furniture to paint the RF attenuation layer.

---

## Over-The-Air (OTA) Firmware Updates

All three environments use `min_spiffs.csv` (`2 × 1.9 MB` app slots, compatible with 4 MB, 8 MB, and 16 MB flash chips).

- **Master (Node 1):** Open `http://esp32-csi-master.local`, select `.pio/build/esp32s3_master/firmware.bin`, or run `./flash.sh ota esp32s3_master`.
- **Satellites (Node 2 & Node 3):**
  1. Click **"Wake Node 2 (S3) in OTA Mode"** or **"Wake Node 3 (C3) in OTA Mode"** in `http://esp32-csi-master.local` (or hold `BOOT` on power-on for ~1.5 s).
  2. The node joins Wi-Fi as `esp32-csi-node2.local` or `esp32-csi-node3.local` for **3 minutes**.
  3. Run `./flash.sh ota esp32s3_node2` or `./flash.sh ota esp32c3_node3`.

---

## Home Assistant Integration (MQTT Auto-Discovery & REST)

### Option 1 — MQTT Auto-Discovery
Set `MQTT_HOST`, `MQTT_USER`, and `MQTT_PASS` in `docker-compose.yml`. On startup, the server registers an **`ESP32-CSI Mesh Radar`** device with entities for:
- `binary_sensor.csi_presence`, `binary_sensor.csi_unknown_presence`, `binary_sensor.csi_2_4ghz_rf_interference`
- `sensor.csi_people_moving`, `sensor.csi_people_still`, `sensor.csi_pets_detected`, `sensor.csi_breathing_rate`, `sensor.csi_ml_scene`, `sensor.csi_known_ble_nearby`, `sensor.csi_active_rf_links`

### Option 2 — Zero-Broker REST Endpoint (`GET /api/ha`)
```yaml
rest:
  - resource: http://<SERVER_IP>:8095/api/ha
    scan_interval: 2
    binary_sensor:
      - name: "CSI Presence"
        value_template: "{{ value_json.presence }}"
        device_class: occupancy
      - name: "CSI Unknown Presence"
        value_template: "{{ value_json.unknown_presence }}"
        device_class: motion
      - name: "CSI Microwave Interference"
        value_template: "{{ value_json.rf_interference }}"
        device_class: problem
    sensor:
      - name: "CSI People Moving"
        value_template: "{{ value_json.people_moving }}"
      - name: "CSI People Still"
        value_template: "{{ value_json.people_still }}"
      - name: "CSI Pets"
        value_template: "{{ value_json.pets }}"
      - name: "CSI ML Scene"
        value_template: "{{ value_json.ml_scene }}"
      - name: "CSI Breathing RPM"
        value_template: "{{ value_json.breath_rpm }}"
        unit_of_measurement: "rpm"
```

---

## Physical Limitations & Expectations

- **Wall Mapping:** Standard 2.4 GHz Wi-Fi (20/40 MHz bandwidth) has a time-of-flight range resolution of ~3.7–7.5 m, so 3 fixed ESP32 boards cannot generate a LiDAR-like millimeter CAD map automatically. This project pairs an editable floorplan with a **portable RF attenuation survey mode** (excess dB loss + multipath spread) to highlight signal-blocking walls and obstacles.
- **Presence & Respiration:** Breathing detection (`0.15–0.55 Hz`) works best when the person is within 1–3 m of an active Fresnel link and the room has minimal moving mechanical clutter.

---

## Author & Credits

- **Author:** **Eduardo Restrepo**
- **Credits & Acknowledgments:**
  - Huge thanks to **Espressif Systems** and the original creators and contributors of [**`esp-csi`**](https://github.com/espressif/esp-csi), whose pioneering ESP32 Wi-Fi Channel State Information toolkit, drivers, and research examples made DIY Wi-Fi sensing on ESP32 possible.
  - Built with [PlatformIO](https://platformio.org/), [arduino-esp32](https://github.com/espressif/arduino-esp32), [NimBLE-Arduino](https://github.com/h2zero/NimBLE-Arduino), [FastAPI](https://fastapi.tiangolo.com/), and [NumPy](https://numpy.org/).

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
