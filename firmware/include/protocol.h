#pragma once
#include <stdint.h>

// ============================================================================
// Compact binary protocol shared between:
//   - ESP-NOW (Master <-> Satellites, max 250 bytes)
//   - UDP (Master -> Python Docker server, port 5555)
// ============================================================================

#define PROTO_MAGIC      0xC51E
#define PROTO_VERSION    1

#define NUM_SUBCARRIERS  32   // 32 active OFDM subcarriers sampled uniformly
#define MAX_LINKS_PKT    3    // Peer links reported per satellite ESP-NOW pulse (0->N, 1->N, peer->N)
#define MAX_BLE_PKT      4    // BLE sightings piggybacked per satellite pulse

// ESP-NOW message types
enum MeshMsgType : uint8_t {
    MSG_BEACON       = 0x01, // Master -> Broadcast: TDMA sync + channel + CSI pulse
    MSG_PULSE_REPORT = 0x02, // Satellite -> Broadcast: CSI pulse + peer summaries + BLE
    MSG_ENTER_OTA    = 0x03, // Master -> Broadcast: command target satellite to enter Wi-Fi OTA mode
};

// UDP datagram types (Master -> Docker server)
enum UdpPacketType : uint8_t {
    UDP_CSI_LINK   = 0x10, // Directed CSI link sample (tx_node -> rx_node)
    UDP_BLE_BATCH  = 0x11, // Batch of BLE sightings from an observer node
    UDP_NODE_HEART = 0x12, // Node hardware heartbeat
};

#pragma pack(push, 1)

// LinkCsiSample::flags bit definitions
#define CSI_FLAG_VALID            0x01 // Sample is valid
#define CSI_FLAG_HT40_CWB         0x02 // rx_ctrl.cwb == 1 (40 MHz)
#define CSI_FLAG_SIG_HT           0x04 // rx_ctrl.sig_mode >= 1 (802.11n HT)
#define CSI_FLAG_LAYOUT_CENTERED  0x08 // Receiver CSI buffer used centered [-32..+31] layout
#define CSI_FLAG_V2_METRICS       0x10 // v2: linear-sanitized phase_jitter + reserved=(ratio_std<<8 | age_ms_x2)

// CSI summary for a directed link observed by `rx_node` from `tx_node` (48 bytes — wire-compatible)
struct LinkCsiSample {
    uint8_t  tx_node;                     // 0=Router/GW, 1=Master S3, 2=Node2 S3, 3=Node3 C3
    uint8_t  rx_node;                     // Observer node ID
    int8_t   rssi;                        // dBm
    int8_t   noise_floor;                 // dBm
    uint16_t seq;                         // Per-link sequence counter
    uint16_t amp_mean_x10;                // Mean amplitude * 10
    uint16_t amp_std_x10;                 // Subcarrier std dev (multipath spread) * 10
    uint16_t phase_jitter_x100;           // v2: linear-sanitized phase residual RMS (STO/CFO removed) * 100
    uint8_t  channel;                     // Active Wi-Fi channel
    uint8_t  flags;                       // CSI_FLAG_* bitmask
    uint16_t reserved;                    // v2: low byte = capture age_ms/2 (0..510ms), high byte = CSI subcarrier-ratio dispersion * 10
    uint8_t  subcarriers[NUM_SUBCARRIERS];// 32 strictly valid, frequency-ordered active OFDM subcarrier amplitudes (0..255)
};

// Compact BLE sighting (12 bytes)
struct BleSighting {
    uint8_t  mac[6];
    int8_t   rssi;
    uint8_t  addr_type;                   // 0=public, 1=random
    int8_t   tx_power;                    // -127 if unknown
    uint8_t  flags;                       // bit0=has_name
    uint16_t company_id;                  // Bluetooth SIG company ID
};

// TDMA Beacon sent by Master (28 bytes)
struct EspNowBeacon {
    uint16_t magic;
    uint8_t  version;
    uint8_t  msg_type;                    // MSG_BEACON
    uint8_t  src_node;                    // 1
    uint8_t  channel;
    uint8_t  slot_ms;
    uint8_t  flags;
    uint32_t seq;
    uint32_t master_ms;
    uint8_t  master_mac[6];
    uint8_t  router_bssid[6];             // Router BSSID so satellites also capture passive 0->2 / 0->3 CSI!
};

// CSI Pulse + Telemetry Report sent by Satellites in their TDMA slot (160 bytes)
struct EspNowPulseReport {
    uint16_t magic;
    uint8_t  version;
    uint8_t  msg_type;                    // MSG_PULSE_REPORT
    uint8_t  src_node;                    // 2 or 3
    uint8_t  chip_type;                   // 1=S3, 2=C3
    uint8_t  channel;
    uint8_t  num_links;                   // 0..MAX_LINKS_PKT
    uint8_t  num_ble;                     // 0..MAX_BLE_PKT
    uint8_t  flags;
    uint16_t free_heap_kb;
    uint32_t seq;
    LinkCsiSample links[MAX_LINKS_PKT];
    BleSighting   ble[MAX_BLE_PKT];
};

// On-demand OTA trigger broadcast from Master to Satellites (104 bytes)
struct EspNowOtaTrigger {
    uint16_t magic;
    uint8_t  version;
    uint8_t  msg_type;                    // MSG_ENTER_OTA
    uint8_t  target_node;                 // 2, 3, or 0xFF (all satellites)
    uint8_t  reserved;
    char     ssid[33];
    char     pass[65];
};

// UDP Packet: 1 directed CSI link sample (58 bytes)
struct UdpCsiPacket {
    uint16_t magic;
    uint8_t  version;
    uint8_t  pkt_type;                    // UDP_CSI_LINK
    uint32_t master_ms;
    uint8_t  rx_chip_type;
    uint8_t  reserved;
    LinkCsiSample sample;
};

// UDP Packet: BLE sightings batch (106 bytes)
struct UdpBlePacket {
    uint16_t magic;
    uint8_t  version;
    uint8_t  pkt_type;                    // UDP_BLE_BATCH
    uint32_t master_ms;
    uint8_t  observer_node;
    uint8_t  count;
    BleSighting items[8];
};

// UDP Packet: Node heartbeat (29 bytes)
struct UdpHeartbeatPacket {
    uint16_t magic;
    uint8_t  version;
    uint8_t  pkt_type;                    // UDP_NODE_HEART
    uint32_t master_ms;
    uint8_t  node_id;
    uint8_t  chip_type;
    uint8_t  channel;
    uint8_t  is_master;
    int8_t   sta_rssi;
    uint8_t  mac[6];
    uint16_t free_heap_kb;
    uint32_t csi_rx_total;
    uint32_t ble_seen_total;
};

#pragma pack(pop)
