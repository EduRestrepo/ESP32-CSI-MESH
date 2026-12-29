# ESP32-CSI Mesh + BLE: 2D RF Tomography & Presence Radar

A multi-node **Wi-Fi Channel State Information (CSI)** + **Bluetooth Low Energy (BLE)** sensing platform built for a 3-node ESP32 mesh (2× **ESP32-S3 DevKitC** + 1× **ESP32-C3 Mini**) paired with a real-time **Dockerized RF Tomography & Signal Processing Server**.

It transforms three inexpensive ESP32 boards into a device-free indoor radar capable of:
- **Full 9-Link / 6-Edge Quadrilateral 2D Radio Tomographic Imaging (RTI)** with cached Fresnel weight matrices, SNR-weighted edge fusion, **iterative CLEAN edge-deconvolution** (eliminates opposite-endpoint double counting), and a **2D Constant-Velocity Kalman Filter** with corridor handover and birth hysteresis
- **Spectral FFT + Trainable Machine Learning (`RandomForest`) Classifier**: record 15-second labeled scenes right from the dashboard (`Empty room`, `1 Person still`, `Person walking`, `Multiple people`, `Pet (cat / dog)`, `Microwave`) to train a model tailored to your home's exact RF walls and occupants
- **Seated-Aware Presence, Bidirectional Pet Detection & Rigid-Shift Auto-Healer**: separates calm seated people (with breathing rate in RPM) from walking motion, detects low-mass bidirectional pet crossings, and gradually absorbs non-breathing static objects (moved chairs, water buckets, opened doors, or bumped antennas) into the background
- **GPU-Smoothed Motion-Only Radar Dashboard**: responsive English web UI with smooth thermal glow, live visual sensitivity slider, bidirectional Fresnel link indicators, and **multi-node BLE 2D trilateration with rotating-MAC (Apple Continuity) spatial clustering**
- **Smart Quiet Calibration & Persistent Baselines**: waits for stillness automatically before locking and persisting per-link noise floors (`data/baseline.json`) across restarts
- **2.4 GHz RF Interference (Microwave) Guard**: detects sustained simultaneous broadband phase-jitter & dynamic spikes across the mesh and pauses tracking to prevent phantom targets
- **24-Hour Accumulated Traffic Heatmap & RF Wall Attenuation Scanner**: visualize daily indoor activity patterns or walk with the ESP32-C3 Mini to map excess wall path-loss (dB)
- **Full Wireless OTA Updates** across all 3 nodes (ArduinoOTA + Web OTA on Master, plus ESP-NOW on-demand OTA wake-up for Satellites)

---

## Architecture

```
                     Wi-Fi CSI + ESP-NOW TDMA Mesh (25 Hz)
  ┌─────────────────────────┐                   ┌─────────────────────────┐
  │  Node 2: ESP32-S3       │◄─── Link 2↔3 ────►│  Node 3: ESP32-C3 Mini  │
  │  Satellite (CSI + BLE)  │                   │  Satellite + RF Scanner │
  └───────────▲─────────────┘                   └─────────────▲───────────┘
              │                                               │
           Link 1↔2                                        Link 1↔3
              │                                               │
              └──────────────►┌──────────────────┐◄───────────┘
                              │ Node 1: ESP32-S3 │◄── Link 0→1 (Router Ping)
                              │ Master + Bridge  │
                              │ + Local Web/OTA  │
                              └────────┬─────────┘
                                       │ Binary UDP (Port 5555)
                                       ▼
                     ┌────────────────────────────────────┐
                     │  Docker Server (FastAPI + NumPy)   │
                     │  • 2D Fresnel RTI Heatmap          │
                     │  • FFT Breathing / Walk / Pet      │
                     │  • BLE Multi-Node Trilateration    │
                     │  • Wall Attenuation RF Mapper      │
                     │  • WebSocket Dashboard (:8095)     │
                     │  • Optional MQTT → Home Assistant  │
                     └────────────────────────────────────┘
```

### How the Mesh Works
1. **TDMA Synchronized ESP-NOW Pulses (`25 Hz`):** Every `40 ms`, **Node 1 (Master)** broadcasts a compact ESP-NOW beacon. Node 2 replies in slot `+12 ms`, and Node 3 replies in slot `+24 ms`.
2. **Every Packet Is a Radar Pulse:** Because ESP-NOW frames are received directly by the Wi-Fi baseband with promiscuous MGMT+DATA CSI enabled, every transmitted beacon or report triggers the hardware CSI callback (`wifi_csi_info_t`) on the other two nodes—measuring 32 active OFDM subcarrier amplitudes, RSSI, multipath spread, and differential phase jitter.
3. **Zero-Config Channel Lock on Satellites:** Satellites automatically hop channels `1–13` whenever the Master beacon is absent and lock onto the Master's active Wi-Fi channel automatically.
4. **Coexistence-Safe Staggered BLE Scanning:** Using **NimBLE-Arduino**, each node runs short passive BLE scans (`320 ms` every `4.5 s`), staggered by `NODE_ID` so at least two nodes remain dedicated to CSI at all times.

---

## Hardware Requirements

| Role | Board | PlatformIO Environment | Responsibilities |
| :--- | :--- | :--- | :--- |
| **Node 1 (Master)** | ESP32-S3 DevKitC | `esp32s3_master` | Wi-Fi STA + Fallback AP, TDMA beacon, Router CSI ping (`0→1`), UDP bridge, Web Config & OTA manager |
| **Node 2 (Satellite)** | ESP32-S3 DevKitC | `esp32s3_node2` | ESP-NOW CSI (`1→2`, `3→2`), BLE scanner, on-demand OTA |
| **Node 3 (Satellite / Scanner)** | ESP32-C3 Mini (SuperMini / DevKitM) | `esp32c3_node3` | ESP-NOW CSI (`1→3`, `2→3`), BLE scanner, portable RF obstacle scanner, on-demand OTA |
| **Processing Server** | Any Linux / Docker host (Raspberry Pi, mini-PC, x86) | `docker-compose.yml` | UDP ingestion (`5555/udp`), NumPy RTI + FFT + BLE fusion, Web UI (`8095/tcp`) |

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
│   │   ├── protocol.h              # Packed binary ESP-NOW & UDP structs
│   │   └── secrets.example.h       # Template -> copy to secrets.h (gitignored)
│   └── src/
│       ├── main.cpp                # Unified Master + Satellite firmware
│       └── web_master.h            # Master local Web UI & OTA manager
└── server/
    ├── Dockerfile
    ├── requirements.txt
    └── app/
        ├── main.py                 # FastAPI, WebSocket, UDP receiver & optional MQTT
        ├── engine.py               # Coverage-normalized RTI, FFT, Kalman & BLE fusion
        ├── ml_classifier.py        # 42-feature RandomForest live scene classifier
        ├── storage.py              # Floorplan, walls, baseline & 24h traffic persistence
        └── static/index.html       # Responsive 2D Floorplan, ML & Spectrum UI
```

---

## Quick Start

### 1. Configure Wi-Fi & Server Credentials
Copy the template secrets file and edit your Wi-Fi SSID, password, and Docker host IP:
```bash
cp firmware/include/secrets.example.h firmware/include/secrets.h
# Edit firmware/include/secrets.h with your SSID, password, OTA password & Server IP
```
*(Note: `firmware/include/secrets.h` is listed in `.gitignore` so credentials are never committed to GitHub.)*

### 2. Start the RF Tomography Server (Docker)
```bash
docker compose up -d --build
```
- **2D Radar Dashboard:** `http://<SERVER_IP>:8095`
- **UDP Telemetry Port:** `5555/udp`

### 3. Build & Flash the 3 ESP32 Nodes (First-Time USB Flash)
Flash the boards one at a time in this order:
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
1. Place the 3 nodes roughly in a **triangle** around the room or hallway (e.g., 1–1.5 m height, clear of metal surfaces).
2. Open the dashboard (`http://<SERVER_IP>:8095`), switch to **"Move nodes"** mode, and drag `N0` (Router), `N1`, `N2`, `N3` to their real coordinates on the 2D floorplan.
3. Use **"Draw walls"** to sketch your room layout.
4. Click **"Recalibrate baseline"** while the room is empty (takes ~1 second).
5. *(Optional)* Switch to **"RF Obstacle Scanner"** mode, carry **Node 3 (ESP32-C3 Mini)** on a power bank, and click your position on the map at different points behind walls/furniture to paint the RF attenuation layer.

---

## Over-The-Air (OTA) Firmware Updates

All three environments use the `min_spiffs.csv` dual-OTA partition table (`2 × 1.9 MB` app slots, compatible with 4 MB, 8 MB, and 16 MB flash chips).

### Updating the Master (Node 1)
- **Web Browser:** Open `http://esp32-csi-master.local` (or its STA IP), select `.pio/build/esp32s3_master/firmware.bin`, and click **Flash Master OTA**.
- **CLI (`espota`):**
  ```bash
  ./flash.sh ota esp32s3_master
  ```

### Updating Satellites (Node 2 & Node 3) Wirelessly
During normal operation, satellites run pure ESP-NOW (no STA IP) for maximum CSI stability. To update them over Wi-Fi:
1. Open `http://esp32-csi-master.local` and click **"Wake Node 2 (S3) in OTA Mode"** or **"Wake Node 3 (C3) in OTA Mode"** (the Master broadcasts `MSG_ENTER_OTA` over ESP-NOW).
   - *Manual fallback:* Hold the **BOOT** button (`GPIO0` on S3, `GPIO9` on C3) while powering on the satellite for ~1.5 seconds.
2. The satellite connects to Wi-Fi as `esp32-csi-node2.local` or `esp32-csi-node3.local` for **3 minutes** (it automatically reboots back to CSI mesh mode after timeout).
3. Flash via browser (`http://esp32-csi-node2.local`) or CLI:
   ```bash
   ./flash.sh ota esp32s3_node2
   ./flash.sh ota esp32c3_node3
   ```

---

## Home Assistant Integration (MQTT Auto-Discovery & REST)

### Option 1 — MQTT Auto-Discovery (Recommended if you run Mosquitto)
Set `MQTT_HOST`, `MQTT_USER`, and `MQTT_PASS` in `docker-compose.yml`. On startup, the server automatically registers a **`ESP32-CSI Mesh Radar`** device in Home Assistant with entities for:
- `binary_sensor.csi_presence`, `binary_sensor.csi_unknown_presence`, `binary_sensor.csi_2_4ghz_rf_interference`
- `sensor.csi_people_moving`, `sensor.csi_people_still`, `sensor.csi_pets_detected`, `sensor.csi_breathing_rate`, `sensor.csi_ml_scene`, `sensor.csi_known_ble_nearby`, `sensor.csi_active_rf_links`

### Option 2 — Zero-Broker REST Endpoint (`GET /api/ha`)
Add to Home Assistant's `configuration.yaml` (optional):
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

- **Wall Mapping:** Standard 2.4 GHz Wi-Fi (20/40 MHz bandwidth) has a time-of-flight range resolution of ~3.7–7.5 m, so 3 fixed ESP32 boards cannot generate a LiDAR-like millimeter CAD map automatically. Instead, this project combines a user-editable floorplan with a **portable RF attenuation survey mode** (excess dB loss + multipath spread) to highlight signal-blocking walls and obstacles.
- **Presence & Respiration:** Breathing detection (`0.15–0.55 Hz`) works best when the person is within 1–3 m of an active Fresnel link and the room has minimal moving mechanical clutter.

---

## Author & Credits

- **Author:** **Eduardo Restrepo**
- **Credits & Acknowledgments:**
  - Huge thanks to **Espressif Systems** and the original creators and contributors of [**`esp-csi`**](https://github.com/espressif/esp-csi), whose pioneering ESP32 Wi-Fi Channel State Information toolkit, drivers, and research examples made DIY Wi-Fi sensing on ESP32 possible.
  - Built with [PlatformIO](https://platformio.org/), [arduino-esp32](https://github.com/espressif/arduino-esp32), [NimBLE-Arduino](https://github.com/h2zero/NimBLE-Arduino), [FastAPI](https://fastapi.tiangolo.com/), and [NumPy](https://numpy.org/).

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
