#include <Arduino.h>
#include <WiFi.h>
#include <esp_wifi.h>
#include <esp_now.h>
#include <ESPmDNS.h>
#include <ArduinoOTA.h>
#include <WebServer.h>
#include <Update.h>
#include <math.h>
#include <string.h>

#include "config.h"
#include "protocol.h"
#include "web_master.h"

#if BLE_SCAN_ENABLED
#include <NimBLEDevice.h>
#endif

#if NODE_ROLE_MASTER
#include <WiFiUdp.h>
#include <Preferences.h>
#include <lwip/inet.h>
#include <ping/ping_sock.h>
#endif

// ============================================================================
// Shared Runtime State (CSI + ESP-NOW Mesh + BLE + OTA)
// ============================================================================
static const uint8_t BROADCAST_MAC[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

// Known peer MAC table: 0=Router BSSID, 1=Master S3, 2=Node2 S3, 3=Node3 C3
static uint8_t  peerMacs[4][6] = {{0}};
static bool     peerMacValid[4] = {false, false, false, false};

static portMUX_TYPE csiMux = portMUX_INITIALIZER_UNLOCKED;
static LinkCsiSample latestCsi[4];
static bool          csiDirty[4] = {false, false, false, false};
static uint16_t      csiSeqCounter[4] = {0, 0, 0, 0};
static int64_t       csiLastUs[4] = {0, 0, 0, 0};
static volatile uint32_t totalCsiRx = 0;

static uint8_t myMac[6] = {0};
static uint8_t currentChannel = DEFAULT_WIFI_CHANNEL;

// Local BLE sighting buffer
static constexpr uint8_t BLE_BUF_MAX = 8;
static BleSighting bleBuf[BLE_BUF_MAX];
static uint8_t     bleBufCount = 0;
static bool        bleBufDirty = false;
static uint32_t    totalBleSeen = 0;
static bool        bleScanning = false;
static uint32_t    bleScanStartMs = 0;
static uint32_t    lastBleScanMs = 0;

static WebServer webServer(80);

#if NODE_ROLE_MASTER
// ============================================================================
// Master-only state
// ============================================================================
static Preferences prefs;
static String cfgSsid = WIFI_STA_SSID_DEFAULT;
static String cfgPass = WIFI_STA_PASS_DEFAULT;
static String cfgServerIp = SERVER_IP_DEFAULT;
static uint16_t cfgServerPort = SERVER_UDP_PORT_DEFAULT;

static WiFiUDP udp;
static IPAddress serverIpAddr;
static esp_ping_handle_t pingHandle = nullptr;

static uint32_t beaconSeq = 0;
static uint32_t lastBeaconMs = 0;
static uint32_t lastHeartbeatMs = 0;
static uint32_t udpTxTotal = 0;
static volatile uint32_t dbgEspNowRxAny = 0;
static volatile uint32_t dbgBeaconTxOk = 0;
static volatile uint32_t dbgBeaconTxFail = 0;
static volatile int dbgLastRxLen = 0;
static volatile uint8_t dbgLastRxType = 0;
static int dbgLastBeaconErr = 0;

static void onEspNowSend(const uint8_t* mac, esp_now_send_status_t status) {
    (void)mac;
    if (status == ESP_NOW_SEND_SUCCESS) dbgBeaconTxOk++;
    else dbgBeaconTxFail++;
}

static portMUX_TYPE rxMux = portMUX_INITIALIZER_UNLOCKED;
static constexpr uint8_t SAT_QUEUE_SIZE = 8;
struct QueuedReport {
    bool used;
    uint8_t src_mac[6];
    EspNowPulseReport rep;
};
static QueuedReport satQueue[SAT_QUEUE_SIZE];
static uint32_t satLastSeenMs[4] = {0, 0, 0, 0};
static uint8_t  satChipType[4] = {0, CHIP_TYPE_CODE, 0, 0};
static uint16_t satHeapKb[4] = {0, 0, 0, 0};
static uint32_t satPackets[4] = {0, 0, 0, 0};
#else
// ============================================================================
// Satellite-only state (Node 2 ESP32-S3 / Node 3 ESP32-C3 Mini)
// ============================================================================
static volatile bool     pendingSlotTx = false;
static volatile uint32_t slotTxAtMs = 0;
static volatile uint32_t lastBeaconRxMs = 0;
static volatile uint32_t satBeaconRxCnt = 0;
static volatile bool     channelLocked = false;
static uint32_t          satSeq = 0;
static uint32_t          lastHopMs = 0;
static uint32_t          lastSatLogMs = 0;
static int               satLastTxErr = 0;
static uint8_t           hopChannel = 1;

// On-demand OTA mode state for satellites
static volatile bool     otaRequested = false;
static bool              otaActive = false;
static uint32_t          otaStartMs = 0;
static char              otaSsid[33] = WIFI_STA_SSID_DEFAULT;
static char              otaPass[65] = WIFI_STA_PASS_DEFAULT;
#endif

// ============================================================================
// Shared OTA Helpers (ArduinoOTA + HTTP Multipart /api/ota)
// ============================================================================
static void setupArduinoOta(const char* hostname) {
    ArduinoOTA.setHostname(hostname);
    ArduinoOTA.setPassword(OTA_PASSWORD);
    ArduinoOTA.onStart([]() {
        Serial.println("[OTA] Starting firmware update...");
        esp_wifi_set_csi(false);
    });
    ArduinoOTA.onEnd([]() {
        Serial.println("\n[OTA] Update complete! Rebooting...");
    });
    ArduinoOTA.onProgress([](unsigned int progress, unsigned int total) {
        if (total > 0) {
            Serial.printf("[OTA] Progress: %u%%\r", (progress * 100U) / total);
        }
    });
    ArduinoOTA.onError([](ota_error_t error) {
        Serial.printf("[OTA] Error[%u]\n", (unsigned)error);
    });
    ArduinoOTA.begin();
    Serial.printf("[OTA] ArduinoOTA ready: %s.local (password protected)\n", hostname);
}

static void registerHttpOtaEndpoint() {
    webServer.on(
        "/api/ota",
        HTTP_POST,
        []() {
            bool ok = !Update.hasError();
            webServer.send(ok ? 200 : 500, "application/json", ok ? "{\"ok\":true}" : "{\"ok\":false}");
            if (ok) {
                delay(400);
                ESP.restart();
            }
        },
        []() {
            HTTPUpload& upload = webServer.upload();
            if (upload.status == UPLOAD_FILE_START) {
                Serial.printf("[WEB-OTA] Receiving: %s\n", upload.filename.c_str());
                esp_wifi_set_csi(false);
                if (!Update.begin(UPDATE_SIZE_UNKNOWN)) {
                    Update.printError(Serial);
                }
            } else if (upload.status == UPLOAD_FILE_WRITE) {
                if (Update.write(upload.buf, upload.currentSize) != upload.currentSize) {
                    Update.printError(Serial);
                }
            } else if (upload.status == UPLOAD_FILE_END) {
                if (Update.end(true)) {
                    Serial.printf("[WEB-OTA] Success: %u bytes\n", upload.totalSize);
                } else {
                    Update.printError(Serial);
                }
            }
        });
}

// ============================================================================
// MAC & Hardware CSI Callback
// ============================================================================
static int findPeerNodeByMac(const uint8_t* mac) {
    for (int i = 0; i < 4; ++i) {
        if (peerMacValid[i] && memcmp(peerMacs[i], mac, 6) == 0) {
            return i;
        }
    }
    return -1;
}

static void registerPeerMac(uint8_t nodeId, const uint8_t* mac) {
    if (nodeId >= 4) return;
    if (!peerMacValid[nodeId] || memcmp(peerMacs[nodeId], mac, 6) != 0) {
        memcpy(peerMacs[nodeId], mac, 6);
        peerMacValid[nodeId] = true;
    }
}

static void IRAM_ATTR promiscuousNoopCb(void* buf, wifi_promiscuous_pkt_type_t type) {
    (void)buf;
    (void)type;
}

static void wifiCsiCallback(void* ctx, wifi_csi_info_t* info) {
    (void)ctx;
    if (!info || !info->buf || info->len < 64) return;

    int txNode = findPeerNodeByMac(info->mac);
    if (txNode < 0 || txNode == NODE_ID) return;

    // Rate-limit CSI math BEFORE heavy sqrtf/atan2f:
    // Router (txNode==0) capped at 25 Hz (40ms) so high-rate home Wi-Fi traffic never starves RX task!
    int64_t nowUs = esp_timer_get_time();
    int64_t minGapUs = (txNode == 0) ? 40000 : 22000;
    if (nowUs - csiLastUs[txNode] < minGapUs) return;
    csiLastUs[txNode] = nowUs;

    int totalPairs = info->len / 2;
    if (totalPairs < 32) return;

    int startIdx = (totalPairs >= 64) ? 6 : 2;
    int endIdx   = (totalPairs >= 64) ? 58 : (totalPairs - 2);
    int span     = endIdx - startIdx;
    if (span < 16) return;

    uint8_t subAmps[NUM_SUBCARRIERS];
    float sumAmp = 0.0f;
    float sumAmpSq = 0.0f;
    float sumDPhase = 0.0f;
    float sumDPhaseSq = 0.0f;
    float prevPhase = 0.0f;
    int phaseCount = 0;

    for (int k = 0; k < NUM_SUBCARRIERS; ++k) {
        int pairIdx = startIdx + (k * span) / NUM_SUBCARRIERS;
        if (totalPairs == 64 && pairIdx == 32) pairIdx = 33;

        int8_t im = info->buf[pairIdx * 2];
        int8_t re = info->buf[pairIdx * 2 + 1];
        float amp = sqrtf((float)(im * im + re * re));
        float clamped = (amp > 255.0f) ? 255.0f : amp;
        subAmps[k] = (uint8_t)(clamped + 0.5f);

        sumAmp += amp;
        sumAmpSq += amp * amp;

        if (amp > 2.0f) {
            float ph = atan2f((float)im, (float)re);
            if (phaseCount > 0) {
                float dph = ph - prevPhase;
                while (dph > 3.1415926f)  dph -= 6.2831853f;
                while (dph < -3.1415926f) dph += 6.2831853f;
                sumDPhase += dph;
                sumDPhaseSq += dph * dph;
            }
            prevPhase = ph;
            phaseCount++;
        }
    }

    float meanAmp = sumAmp / NUM_SUBCARRIERS;
    float varAmp = (sumAmpSq / NUM_SUBCARRIERS) - (meanAmp * meanAmp);
    float stdAmp = (varAmp > 0.0f) ? sqrtf(varAmp) : 0.0f;

    float stdDPhase = 0.0f;
    if (phaseCount > 2) {
        int nDiff = phaseCount - 1;
        float meanDp = sumDPhase / nDiff;
        float varDp = (sumDPhaseSq / nDiff) - (meanDp * meanDp);
        stdDPhase = (varDp > 0.0f) ? sqrtf(varDp) : 0.0f;
    }

    portENTER_CRITICAL_ISR(&csiMux);
    LinkCsiSample& dst = latestCsi[txNode];
    dst.tx_node = (uint8_t)txNode;
    dst.rx_node = (uint8_t)NODE_ID;
    dst.rssi = info->rx_ctrl.rssi;
    dst.noise_floor = info->rx_ctrl.noise_floor;
    dst.seq = ++csiSeqCounter[txNode];
    dst.amp_mean_x10 = (uint16_t)constrain((int)(meanAmp * 10.0f), 0, 65535);
    dst.amp_std_x10 = (uint16_t)constrain((int)(stdAmp * 10.0f), 0, 65535);
    dst.phase_jitter_x100 = (uint16_t)constrain((int)(stdDPhase * 100.0f), 0, 65535);
    dst.channel = info->rx_ctrl.channel;
    dst.flags = 0x01 | (info->rx_ctrl.cwb ? 0x02 : 0x00);
    dst.reserved = 0;
    memcpy(dst.subcarriers, subAmps, NUM_SUBCARRIERS);
    csiDirty[txNode] = true;
    totalCsiRx++;
    portEXIT_CRITICAL_ISR(&csiMux);
}

static void enableWifiCsi() {
    wifi_promiscuous_filter_t filt = {};
    filt.filter_mask = WIFI_PROMIS_FILTER_MASK_MGMT | WIFI_PROMIS_FILTER_MASK_DATA;
    esp_wifi_set_promiscuous_filter(&filt);
    esp_wifi_set_promiscuous_rx_cb(&promiscuousNoopCb);
    esp_wifi_set_promiscuous(true);

    wifi_csi_config_t csiCfg = {};
    csiCfg.lltf_en = true;
    csiCfg.htltf_en = true;
    csiCfg.stbc_htltf2_en = true;
    csiCfg.ltf_merge_en = true;
    csiCfg.channel_filter_en = true;
    csiCfg.manu_scale = false;
    csiCfg.shift = false;

    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csiCfg));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(&wifiCsiCallback, nullptr));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
    Serial.println("[CSI] Wi-Fi CSI enabled (promiscuous MGMT+DATA).");
}

// ============================================================================
// Non-blocking Passive BLE Scanner (NimBLE)
// ============================================================================
#if BLE_SCAN_ENABLED
static void initBleScanner() {
    NimBLEDevice::init("");
    NimBLEScan* scan = NimBLEDevice::getScan();
    scan->setActiveScan(false);
    scan->setInterval(45);
    scan->setWindow(35);
    scan->setDuplicateFilter(true);
    scan->setMaxResults(16);
    lastBleScanMs = millis() - (BLE_SCAN_INTERVAL_MS - (NODE_ID * 1200));
    Serial.println("[BLE] NimBLE passive scanner ready.");
}

static void tickBleScanner() {
    uint32_t now = millis();
    NimBLEScan* scan = NimBLEDevice::getScan();

    if (!bleScanning) {
        if ((int32_t)(now - lastBleScanMs) >= BLE_SCAN_INTERVAL_MS) {
            scan->clearResults();
            if (scan->start(0, nullptr, false)) {
                bleScanning = true;
                bleScanStartMs = now;
            } else {
                lastBleScanMs = now;
            }
        }
    } else if (now - bleScanStartMs >= BLE_SCAN_DURATION_MS) {
        scan->stop();
        bleScanning = false;
        lastBleScanMs = now;

        NimBLEScanResults results = scan->getResults();
        int cnt = results.getCount();
        uint8_t outCount = 0;

        for (int i = 0; i < cnt && outCount < BLE_BUF_MAX; ++i) {
            NimBLEAdvertisedDevice dev = results.getDevice(i);
            BleSighting item = {};
            const uint8_t* rawAddr = dev.getAddress().getNative();
            for (int b = 0; b < 6; ++b) {
                item.mac[b] = rawAddr[5 - b];
            }
            item.rssi = (int8_t)constrain(dev.getRSSI(), -127, 0);
            item.addr_type = dev.getAddress().getType();
            item.tx_power = dev.haveTXPower() ? (int8_t)dev.getTXPower() : (int8_t)-127;
            item.flags = dev.haveName() ? 0x01 : 0x00;
            item.company_id = 0;
            if (dev.haveManufacturerData()) {
                std::string mfg = dev.getManufacturerData();
                if (mfg.size() >= 2) {
                    item.company_id = (uint16_t)((uint8_t)mfg[0] | ((uint16_t)(uint8_t)mfg[1] << 8));
                }
            }
            bleBuf[outCount++] = item;
            totalBleSeen++;
        }

        if (outCount > 0) {
            bleBufCount = outCount;
            bleBufDirty = true;
        }
        scan->clearResults();
    }
}
#endif

// ============================================================================
// ESP-NOW Callbacks & Initialization
// ============================================================================
static void onEspNowRecv(const uint8_t* mac, const uint8_t* data, int len) {
    if (!mac || !data || len < 4) return;
#if NODE_ROLE_MASTER
    dbgEspNowRxAny++;
    dbgLastRxLen = len;
    dbgLastRxType = data[3];
#endif
    uint16_t magic = (uint16_t)(data[0] | ((uint16_t)data[1] << 8));
    if (magic != PROTO_MAGIC || data[2] != PROTO_VERSION) return;

    uint8_t msgType = data[3];

#if NODE_ROLE_MASTER
    if (msgType == MSG_PULSE_REPORT && len >= (int)sizeof(EspNowPulseReport)) {
        const EspNowPulseReport* rep = reinterpret_cast<const EspNowPulseReport*>(data);
        if (rep->src_node >= 2 && rep->src_node <= 3) {
            registerPeerMac(rep->src_node, mac);
            portENTER_CRITICAL_ISR(&rxMux);
            for (int i = 0; i < SAT_QUEUE_SIZE; ++i) {
                if (!satQueue[i].used) {
                    satQueue[i].used = true;
                    memcpy(satQueue[i].src_mac, mac, 6);
                    memcpy(&satQueue[i].rep, rep, sizeof(EspNowPulseReport));
                    break;
                }
            }
            portEXIT_CRITICAL_ISR(&rxMux);
        }
    }
#else
    if (msgType == MSG_BEACON && len >= 22) {
        const EspNowBeacon* b = reinterpret_cast<const EspNowBeacon*>(data);
        registerPeerMac(1, mac);
        if (len >= (int)sizeof(EspNowBeacon)) {
            bool bssidNonZero = false;
            for (int i = 0; i < 6; ++i) {
                if (b->router_bssid[i] != 0) { bssidNonZero = true; break; }
            }
            if (bssidNonZero) {
                registerPeerMac(0, b->router_bssid);
            }
        }
        currentChannel = b->channel;
        channelLocked = true;
        lastBeaconRxMs = millis();
        satBeaconRxCnt++;

        uint32_t delayMs = (uint32_t)(NODE_ID - 1) * (uint32_t)b->slot_ms;
        slotTxAtMs = lastBeaconRxMs + delayMs;
        pendingSlotTx = true;
    } else if (msgType == MSG_PULSE_REPORT && len >= (int)sizeof(EspNowPulseReport)) {
        const EspNowPulseReport* rep = reinterpret_cast<const EspNowPulseReport*>(data);
        if (rep->src_node != NODE_ID && rep->src_node >= 1 && rep->src_node <= 3) {
            registerPeerMac(rep->src_node, mac);
        }
    } else if (msgType == MSG_ENTER_OTA && len >= (int)sizeof(EspNowOtaTrigger)) {
        const EspNowOtaTrigger* trig = reinterpret_cast<const EspNowOtaTrigger*>(data);
        if (trig->target_node == NODE_ID || trig->target_node == 0xFF) {
            strncpy(otaSsid, trig->ssid, sizeof(otaSsid) - 1);
            otaSsid[sizeof(otaSsid) - 1] = '\0';
            strncpy(otaPass, trig->pass, sizeof(otaPass) - 1);
            otaPass[sizeof(otaPass) - 1] = '\0';
            otaRequested = true;
        }
    }
#endif
}

static bool initEspNow() {
    if (esp_now_init() != ESP_OK) {
        Serial.println("[ESP-NOW] esp_now_init() failed");
        return false;
    }
    esp_now_register_recv_cb(onEspNowRecv);
#if NODE_ROLE_MASTER
    esp_now_register_send_cb(onEspNowSend);
#endif

    esp_now_peer_info_t peer = {};
    memcpy(peer.peer_addr, BROADCAST_MAC, 6);
    peer.channel = 0;
    peer.encrypt = false;
    peer.ifidx = WIFI_IF_STA;

    if (esp_now_add_peer(&peer) != ESP_OK) {
        Serial.println("[ESP-NOW] Failed to add broadcast peer");
        return false;
    }
    // Explicit 6 Mbps OFDM rate on BOTH Master & Satellites:
    // 100% compatible across HT20/HT40+ and triggers full L-LTF OFDM CSI in all directions (1<->2, 1<->3, 2<->3)!
    esp_wifi_config_espnow_rate(WIFI_IF_STA, WIFI_PHY_RATE_6M);
    Serial.println("[ESP-NOW] Initialized with broadcast peer.");
    return true;
}

// ============================================================================
// MASTER ROLE (Wi-Fi STA+AP, UDP Bridge, Gateway Ping, Web Config & OTA)
// ============================================================================
#if NODE_ROLE_MASTER

static void loadConfig() {
    prefs.begin("csi_mesh", false);
    cfgSsid = prefs.getString("ssid", WIFI_STA_SSID_DEFAULT);
    cfgPass = prefs.getString("pass", WIFI_STA_PASS_DEFAULT);
    cfgServerIp = prefs.getString("srv_ip", SERVER_IP_DEFAULT);
    cfgServerPort = prefs.getUShort("srv_port", SERVER_UDP_PORT_DEFAULT);
    prefs.end();
    serverIpAddr.fromString(cfgServerIp);
}

static void saveConfig(const String& ssid, const String& pass, const String& srvIp, uint16_t srvPort) {
    prefs.begin("csi_mesh", false);
    prefs.putString("ssid", ssid);
    if (pass.length() > 0) prefs.putString("pass", pass);
    prefs.putString("srv_ip", srvIp);
    prefs.putUShort("srv_port", srvPort);
    prefs.end();
}

static void sendUdpBytes(const void* buf, size_t len) {
    if (WiFi.status() != WL_CONNECTED && WiFi.softAPgetStationNum() == 0) return;
    if ((uint32_t)serverIpAddr == 0) return;
    udp.beginPacket(serverIpAddr, cfgServerPort);
    udp.write(reinterpret_cast<const uint8_t*>(buf), len);
    if (udp.endPacket()) {
        udpTxTotal++;
    }
}

static void sendUdpCsiSample(const LinkCsiSample& sample, uint8_t rxChipType) {
    UdpCsiPacket pkt = {};
    pkt.magic = PROTO_MAGIC;
    pkt.version = PROTO_VERSION;
    pkt.pkt_type = UDP_CSI_LINK;
    pkt.master_ms = millis();
    pkt.rx_chip_type = rxChipType;
    pkt.sample = sample;
    sendUdpBytes(&pkt, sizeof(pkt));
}

static void sendUdpBleBatch(uint8_t observerNode, const BleSighting* items, uint8_t count) {
    if (count == 0) return;
    UdpBlePacket pkt = {};
    pkt.magic = PROTO_MAGIC;
    pkt.version = PROTO_VERSION;
    pkt.pkt_type = UDP_BLE_BATCH;
    pkt.master_ms = millis();
    pkt.observer_node = observerNode;
    pkt.count = (count > 8) ? 8 : count;
    memcpy(pkt.items, items, pkt.count * sizeof(BleSighting));
    sendUdpBytes(&pkt, sizeof(pkt));
}

static void sendUdpHeartbeat(uint8_t nodeId, uint8_t chipType, uint8_t ch, bool isMaster,
                             int8_t staRssi, const uint8_t* mac, uint16_t heapKb,
                             uint32_t csiTot, uint32_t bleTot) {
    UdpHeartbeatPacket pkt = {};
    pkt.magic = PROTO_MAGIC;
    pkt.version = PROTO_VERSION;
    pkt.pkt_type = UDP_NODE_HEART;
    pkt.master_ms = millis();
    pkt.node_id = nodeId;
    pkt.chip_type = chipType;
    pkt.channel = ch;
    pkt.is_master = isMaster ? 1 : 0;
    pkt.sta_rssi = staRssi;
    memcpy(pkt.mac, mac, 6);
    pkt.free_heap_kb = heapKb;
    pkt.csi_rx_total = csiTot;
    pkt.ble_seen_total = bleTot;
    sendUdpBytes(&pkt, sizeof(pkt));
}

static void broadcastSatelliteOta(uint8_t targetNode) {
    EspNowOtaTrigger trig = {};
    trig.magic = PROTO_MAGIC;
    trig.version = PROTO_VERSION;
    trig.msg_type = MSG_ENTER_OTA;
    trig.target_node = targetNode;
    strncpy(trig.ssid, cfgSsid.c_str(), sizeof(trig.ssid) - 1);
    strncpy(trig.pass, cfgPass.c_str(), sizeof(trig.pass) - 1);
    // Broadcast across 3.5s so even a channel-hopping satellite catches the OTA wake on its sweep!
    for (int i = 0; i < 45; ++i) {
        esp_now_send(BROADCAST_MAC, reinterpret_cast<const uint8_t*>(&trig), sizeof(trig));
        delay(80);
    }
    Serial.printf("[OTA] Broadcasted MSG_ENTER_OTA to node %u (3.5s burst)\n", targetNode);
}

#if GATEWAY_PING_ENABLED
static void startGatewayPing() {
    IPAddress gw = WiFi.gatewayIP();
    if ((uint32_t)gw == 0) return;

    const uint8_t* bssid = WiFi.BSSID();
    if (bssid) {
        registerPeerMac(0, bssid);
        Serial.printf("[CSI] Router BSSID registered as Node 0: %02X:%02X:%02X:%02X:%02X:%02X\n",
                      bssid[0], bssid[1], bssid[2], bssid[3], bssid[4], bssid[5]);
    }

    ip_addr_t target = {};
    target.type = IPADDR_TYPE_V4;
    target.u_addr.ip4.addr = (uint32_t)gw;

    esp_ping_config_t cfg = ESP_PING_DEFAULT_CONFIG();
    cfg.target_addr = target;
    cfg.count = ESP_PING_COUNT_INFINITE;
    cfg.interval_ms = GATEWAY_PING_MS;
    cfg.timeout_ms = 250;
    cfg.data_size = 16;

    esp_ping_callbacks_t cbs = {};
    if (esp_ping_new_session(&cfg, &cbs, &pingHandle) == ESP_OK) {
        esp_ping_start(pingHandle);
        Serial.printf("[PING] Gateway CSI ping active -> %s every %d ms\n",
                      gw.toString().c_str(), GATEWAY_PING_MS);
    }
}
#endif

static void setupMasterWeb() {
    webServer.on("/", HTTP_GET, []() {
        webServer.send_P(200, "text/html; charset=utf-8", MASTER_WEB_HTML);
    });

    webServer.on("/api/status", HTTP_GET, []() {
        uint32_t now = millis();
        int activeSats = 0;
        for (int i = 2; i <= 3; ++i) {
            if (satLastSeenMs[i] > 0 && (now - satLastSeenMs[i]) < 5000) activeSats++;
        }
        String json = "{";
        json += "\"node_id\":1,\"role\":\"master\",\"chip\":\"ESP32-S3\",\"ota\":true,";
        json += "\"channel\":" + String(currentChannel) + ",";
        json += "\"sta_ip\":\"" + WiFi.localIP().toString() + "\",";
        json += "\"ap_ip\":\"" + WiFi.softAPIP().toString() + "\",";
        json += "\"sta_rssi\":" + String(WiFi.RSSI()) + ",";
        json += "\"cfg_ssid\":\"" + cfgSsid + "\",";
        json += "\"server_ip\":\"" + cfgServerIp + "\",";
        json += "\"server_port\":" + String(cfgServerPort) + ",";
        json += "\"active_satellites\":" + String(activeSats) + ",";
        json += "\"csi_rx_total\":" + String(totalCsiRx) + ",";
        json += "\"ble_seen_total\":" + String(totalBleSeen) + ",";
        json += "\"udp_tx_total\":" + String(udpTxTotal) + ",";
        json += "\"espnow_rx_any\":" + String(dbgEspNowRxAny) + ",";
        json += "\"last_rx_len\":" + String(dbgLastRxLen) + ",";
        json += "\"last_rx_type\":" + String(dbgLastRxType) + ",";
        json += "\"expect_rep_len\":" + String((int)sizeof(EspNowPulseReport)) + ",";
        json += "\"beacon_err\":" + String(dbgLastBeaconErr) + ",";
        json += "\"beacon_ok\":" + String(dbgBeaconTxOk) + ",";
        json += "\"beacon_fail\":" + String(dbgBeaconTxFail) + ",";
        uint8_t primCh = 0; wifi_second_chan_t secCh = WIFI_SECOND_CHAN_NONE;
        esp_wifi_get_channel(&primCh, &secCh);
        json += "\"hw_ch\":" + String(primCh) + ",\"sec_ch\":" + String((int)secCh) + ",";
        json += "\"free_heap_kb\":" + String(ESP.getFreeHeap() / 1024) + ",";
        json += "\"satellites\":[";
        for (int i = 2; i <= 3; ++i) {
            if (i > 2) json += ",";
            bool online = (satLastSeenMs[i] > 0 && (now - satLastSeenMs[i]) < 5000);
            json += "{\"id\":" + String(i) + ",\"online\":" + String(online ? "true" : "false") +
                    ",\"packets\":" + String(satPackets[i]) +
                    ",\"heap_kb\":" + String(satHeapKb[i]) + "}";
        }
        json += "]}";
        webServer.send(200, "application/json", json);
    });

    webServer.on("/api/config", HTTP_POST, []() {
        String ssid = webServer.arg("ssid");
        String pass = webServer.arg("pass");
        String srvIp = webServer.arg("server_ip");
        uint16_t srvPort = (uint16_t)webServer.arg("server_port").toInt();
        if (ssid.length() > 0 && srvIp.length() > 0 && srvPort >= 1024) {
            saveConfig(ssid, pass, srvIp, srvPort);
            webServer.send(200, "application/json", "{\"ok\":true}");
            delay(500);
            ESP.restart();
        } else {
            webServer.send(400, "application/json", "{\"ok\":false}");
        }
    });

    webServer.on("/api/ota/satellite", HTTP_POST, []() {
        int nid = webServer.arg("node").toInt();
        if (nid == 2 || nid == 3 || nid == 255) {
            broadcastSatelliteOta((uint8_t)nid);
            webServer.send(200, "application/json", "{\"ok\":true}");
        } else {
            webServer.send(400, "application/json", "{\"ok\":false}");
        }
    });

    registerHttpOtaEndpoint();
    webServer.begin();
}

static void setupMaster() {
    loadConfig();
    WiFi.mode(WIFI_AP_STA);
    // ESP32-S3 / C3 Wi-Fi + BLE coexistence requires WIFI_PS_MIN_MODEM (WIFI_PS_NONE aborts coex_enable)
    WiFi.setSleep(true);
    esp_wifi_set_ps(WIFI_PS_MIN_MODEM);

    // Scan visible 2.4 GHz networks for diagnostics & case-insensitive SSID matching
    int nNets = WiFi.scanNetworks(false, false, false, 150);
    bool exactFound = false;
    String altSsid = "";
    Serial.printf("[WIFI] Found %d networks:\n", nNets);
    for (int i = 0; i < nNets; ++i) {
        String s = WiFi.SSID(i);
        Serial.printf("  - '%s' (CH %d, %d dBm)\n", s.c_str(), WiFi.channel(i), WiFi.RSSI(i));
        if (s == cfgSsid) exactFound = true;
        if (!exactFound && s.equalsIgnoreCase(cfgSsid)) {
            altSsid = s;
        }
    }
    WiFi.scanDelete();

    if (!exactFound && altSsid.length() > 0) {
        Serial.printf("[WIFI] '%s' not seen; matching visible network '%s'\n", cfgSsid.c_str(), altSsid.c_str());
        cfgSsid = altSsid;
    }

    Serial.printf("[WIFI] Connecting STA to '%s'...\n", cfgSsid.c_str());
    WiFi.begin(cfgSsid.c_str(), cfgPass.c_str());
    uint32_t t0 = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - t0 < 14000) {
        delay(250);
        Serial.print(".");
    }
    Serial.println();

    if (WiFi.status() == WL_CONNECTED) {
        currentChannel = (uint8_t)WiFi.channel();
        Serial.printf("[WIFI] STA connected! IP=%s  CH=%d  RSSI=%d dBm\n",
                      WiFi.localIP().toString().c_str(), currentChannel, WiFi.RSSI());
        WiFi.softAP(WIFI_AP_SSID, WIFI_AP_PASS, currentChannel);
        if (MDNS.begin("esp32-csi-master")) {
            Serial.println("[mDNS] http://esp32-csi-master.local");
        }
    } else {
        currentChannel = DEFAULT_WIFI_CHANNEL;
        Serial.printf("[WIFI] STA failed; starting fallback AP '%s' on CH %d\n",
                      WIFI_AP_SSID, currentChannel);
        WiFi.softAP(WIFI_AP_SSID, WIFI_AP_PASS, currentChannel);
    }

    WiFi.macAddress(myMac);
    registerPeerMac(1, myMac);
    Serial.printf("[MASTER] MAC=%02X:%02X:%02X:%02X:%02X:%02X  UDP->%s:%u\n",
                  myMac[0], myMac[1], myMac[2], myMac[3], myMac[4], myMac[5],
                  cfgServerIp.c_str(), cfgServerPort);

    udp.begin(5556);
    initEspNow();
    enableWifiCsi();
#if GATEWAY_PING_ENABLED
    if (WiFi.status() == WL_CONNECTED) {
        startGatewayPing();
    }
#endif
#if BLE_SCAN_ENABLED
    initBleScanner();
#endif
    setupArduinoOta("esp32-csi-master");
    setupMasterWeb();
}

static void loopMaster() {
    ArduinoOTA.handle();
    webServer.handleClient();
    uint32_t now = millis();

    // 1) Broadcast TDMA Beacon every TDMA_CYCLE_MS (25 Hz)
    if (now - lastBeaconMs >= TDMA_CYCLE_MS) {
        lastBeaconMs = now;
        EspNowBeacon b = {};
        b.magic = PROTO_MAGIC;
        b.version = PROTO_VERSION;
        b.msg_type = MSG_BEACON;
        b.src_node = 1;
        b.channel = currentChannel;
        b.slot_ms = TDMA_SLOT_MS;
        b.flags = (WiFi.status() == WL_CONNECTED) ? 0x01 : 0x00;
        b.seq = ++beaconSeq;
        b.master_ms = now;
        memcpy(b.master_mac, myMac, 6);
        // Include Router BSSID so satellites also capture passive Router CSI (0->2, 0->3) safely at <=25 Hz!
        if (peerMacValid[0]) {
            memcpy(b.router_bssid, peerMacs[0], 6);
        }
        dbgLastBeaconErr = (int)esp_now_send(BROADCAST_MAC, reinterpret_cast<const uint8_t*>(&b), sizeof(b));
    }

    // 2) Forward local Master CSI links (0->1, 2->1, 3->1) over UDP
    for (int tx = 0; tx < 4; ++tx) {
        if (tx == NODE_ID) continue;
        LinkCsiSample copy;
        bool hasNew = false;
        portENTER_CRITICAL(&csiMux);
        if (csiDirty[tx]) {
            copy = latestCsi[tx];
            csiDirty[tx] = false;
            hasNew = true;
        }
        portEXIT_CRITICAL(&csiMux);

        if (hasNew) {
            sendUdpCsiSample(copy, CHIP_TYPE_CODE);
        }
    }

    // 3) Forward satellite CSI + BLE reports over UDP
    for (int i = 0; i < SAT_QUEUE_SIZE; ++i) {
        QueuedReport item;
        bool valid = false;
        portENTER_CRITICAL(&rxMux);
        if (satQueue[i].used) {
            item = satQueue[i];
            satQueue[i].used = false;
            valid = true;
        }
        portEXIT_CRITICAL(&rxMux);

        if (!valid) continue;
        uint8_t sid = item.rep.src_node;
        if (sid >= 2 && sid <= 3) {
            satLastSeenMs[sid] = now;
            satChipType[sid] = item.rep.chip_type;
            satHeapKb[sid] = item.rep.free_heap_kb;
            satPackets[sid]++;

            for (uint8_t k = 0; k < item.rep.num_links && k < MAX_LINKS_PKT; ++k) {
                sendUdpCsiSample(item.rep.links[k], item.rep.chip_type);
            }
            if (item.rep.num_ble > 0) {
                sendUdpBleBatch(sid, item.rep.ble, item.rep.num_ble);
            }
        }
    }

    // 4) Local Master BLE scan
#if BLE_SCAN_ENABLED
    tickBleScanner();
    if (bleBufDirty) {
        bleBufDirty = false;
        sendUdpBleBatch(1, bleBuf, bleBufCount);
    }
#endif

    // 5) Heartbeat every 1.5s
    if (now - lastHeartbeatMs >= 1500) {
        lastHeartbeatMs = now;
        sendUdpHeartbeat(1, CHIP_TYPE_CODE, currentChannel, true,
                         (int8_t)WiFi.RSSI(), myMac,
                         (uint16_t)(ESP.getFreeHeap() / 1024),
                         totalCsiRx, totalBleSeen);
        for (int sid = 2; sid <= 3; ++sid) {
            if (satLastSeenMs[sid] > 0 && (now - satLastSeenMs[sid]) < 5000) {
                sendUdpHeartbeat(sid, satChipType[sid], currentChannel, false,
                                 0, peerMacs[sid], satHeapKb[sid], satPackets[sid], 0);
            }
        }
    }
}

#else
// ============================================================================
// SATELLITE ROLE (Node 2 ESP32-S3 & Node 3 ESP32-C3 Mini) + On-Demand OTA
// ============================================================================
static void setRadioChannel(uint8_t ch) {
    currentChannel = ch;
    esp_wifi_set_channel(ch, WIFI_SECOND_CHAN_NONE);
}

static void startSatelliteOtaMode() {
    otaActive = true;
    otaStartMs = millis();
    Serial.printf("[SAT-OTA] Entering Wi-Fi OTA mode on SSID '%s'...\n", otaSsid);

    esp_wifi_set_csi(false);
    esp_wifi_set_promiscuous(false);
    esp_now_deinit();
#if BLE_SCAN_ENABLED
    NimBLEDevice::deinit(true);
#endif

    WiFi.mode(WIFI_STA);
    WiFi.begin(otaSsid, otaPass);
    uint32_t t0 = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - t0 < 15000) {
        delay(250);
        Serial.print(".");
    }
    Serial.println();

    char host[32];
    snprintf(host, sizeof(host), "esp32-csi-node%d", NODE_ID);
    if (WiFi.status() == WL_CONNECTED) {
        Serial.printf("[SAT-OTA] Connected! IP=%s  mDNS=http://%s.local\n",
                      WiFi.localIP().toString().c_str(), host);
        MDNS.begin(host);
    } else {
        Serial.println("[SAT-OTA] STA failed; starting fallback OTA AP...");
        WiFi.mode(WIFI_AP);
        WiFi.softAP(host, WIFI_AP_PASS);
    }

    setupArduinoOta(host);
    webServer.on("/", HTTP_GET, []() {
        webServer.send_P(200, "text/html; charset=utf-8", SAT_OTA_WEB_HTML);
    });
    registerHttpOtaEndpoint();
    webServer.begin();
}

static void setupSatellite() {
    // Allow manual OTA recovery by holding BOOT button at power-on
    pinMode(BOOT_BTN_PIN, INPUT_PULLUP);
    delay(200);
    if (digitalRead(BOOT_BTN_PIN) == LOW) {
        delay(1200);
        if (digitalRead(BOOT_BTN_PIN) == LOW) {
            Serial.println("[SAT] BOOT button held -> starting OTA mode!");
            startSatelliteOtaMode();
            return;
        }
    }

    WiFi.mode(WIFI_STA);
    WiFi.disconnect(false, true);
    // Wi-Fi + BLE coexistence on ESP32-S3/C3 requires WIFI_PS_MIN_MODEM
    WiFi.setSleep(true);
    esp_wifi_set_ps(WIFI_PS_MIN_MODEM);
#if CHIP_TYPE_CODE == 2
    // ESP32-C3 SuperMini ceramic antenna: 15 dBm gives +4 dB stronger return on 3->2 while avoiding 19.5 dBm saturation
    WiFi.setTxPower(WIFI_POWER_15dBm);
#endif

    WiFi.macAddress(myMac);
    registerPeerMac(NODE_ID, myMac);
    setRadioChannel(DEFAULT_WIFI_CHANNEL);

    Serial.printf("[SAT NODE %d] Chip=%s MAC=%02X:%02X:%02X:%02X:%02X:%02X\n",
                  NODE_ID, (CHIP_TYPE_CODE == 1 ? "ESP32-S3" : "ESP32-C3"),
                  myMac[0], myMac[1], myMac[2], myMac[3], myMac[4], myMac[5]);

    initEspNow();
    enableWifiCsi();
#if BLE_SCAN_ENABLED
    initBleScanner();
#endif
}

static void loopSatellite() {
    if (otaRequested && !otaActive) {
        otaRequested = false;
        startSatelliteOtaMode();
        return;
    }

    if (otaActive) {
        ArduinoOTA.handle();
        webServer.handleClient();
        if (millis() - otaStartMs > SATELLITE_OTA_TIMEOUT_MS) {
            Serial.println("[SAT-OTA] OTA window expired; rebooting back to CSI mesh.");
            ESP.restart();
        }
        return;
    }

    // Read volatile lastBeaconRxMs BEFORE millis() + use signed diff to prevent
    // uint32_t underflow if onEspNowRecv() preempts loopSatellite() on the Wi-Fi task!
    uint32_t lastRx = lastBeaconRxMs;
    bool locked = channelLocked;
    uint32_t now = millis();

    // 1) Auto-channel discovery if Master beacon is missing
    if (!locked || ((int32_t)(now - lastRx) > (int32_t)SATELLITE_LOST_MS)) {
        if (locked) {
            channelLocked = false;
            Serial.println("[SAT] Master beacon lost; scanning channels 1..13...");
        }
        if ((int32_t)(now - lastHopMs) >= (int32_t)CHANNEL_HOP_DWELL_MS) {
            lastHopMs = now;
            setRadioChannel(hopChannel);
            hopChannel = (hopChannel % 13) + 1;
        }
    }

    // 2) Transmit CSI pulse + telemetry in assigned TDMA slot
    if (pendingSlotTx && (int32_t)(now - slotTxAtMs) >= 0) {
        pendingSlotTx = false;

        EspNowPulseReport rep = {};
        rep.magic = PROTO_MAGIC;
        rep.version = PROTO_VERSION;
        rep.msg_type = MSG_PULSE_REPORT;
        rep.src_node = NODE_ID;
        rep.chip_type = CHIP_TYPE_CODE;
        rep.channel = currentChannel;
        rep.free_heap_kb = (uint16_t)(ESP.getFreeHeap() / 1024);
        rep.seq = ++satSeq;

        uint8_t linkIdx = 0;
        for (int tx = 0; tx <= 3 && linkIdx < MAX_LINKS_PKT; ++tx) {
            if (tx == NODE_ID) continue;
            portENTER_CRITICAL(&csiMux);
            if (csiDirty[tx]) {
                rep.links[linkIdx++] = latestCsi[tx];
                csiDirty[tx] = false;
            }
            portEXIT_CRITICAL(&csiMux);
        }
        rep.num_links = linkIdx;

        if (bleBufDirty && bleBufCount > 0) {
            uint8_t n = (bleBufCount > MAX_BLE_PKT) ? MAX_BLE_PKT : bleBufCount;
            memcpy(rep.ble, bleBuf, n * sizeof(BleSighting));
            rep.num_ble = n;
            bleBufDirty = false;
        }

        satLastTxErr = (int)esp_now_send(BROADCAST_MAC, reinterpret_cast<const uint8_t*>(&rep), sizeof(rep));
    }

    if (now - lastSatLogMs >= 2000) {
        lastSatLogMs = now;
        Serial.printf("[SAT] locked=%d ch=%u bcnRx=%lu txSeq=%lu txErr=%d csiRx=%lu\n",
                      (int)channelLocked, currentChannel, (unsigned long)satBeaconRxCnt,
                      (unsigned long)satSeq, satLastTxErr, (unsigned long)totalCsiRx);
    }

    // 3) Staggered passive BLE scan
#if BLE_SCAN_ENABLED
    if (channelLocked) {
        tickBleScanner();
    }
#endif
}
#endif

// ============================================================================
// Entry Points
// ============================================================================
void setup() {
    Serial.begin(115200);
    delay(400);
    Serial.println();
    Serial.println("===================================================");
    Serial.printf(" ESP32-CSI MESH + BLE + OTA | NODE_ID=%d | ROLE=%s\n",
                  NODE_ID, (NODE_ROLE_MASTER ? "MASTER" : "SATELLITE"));
    Serial.println("===================================================");

#if NODE_ROLE_MASTER
    setupMaster();
#else
    setupSatellite();
#endif
}

void loop() {
#if NODE_ROLE_MASTER
    loopMaster();
#else
    loopSatellite();
#endif
}
