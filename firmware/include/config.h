#pragma once

#if __has_include("secrets.h")
#include "secrets.h"
#else
#include "secrets.example.h"
#endif

#ifndef DEFAULT_WIFI_CHANNEL
#define DEFAULT_WIFI_CHANNEL  6
#endif

#ifndef NODE_ID
#define NODE_ID 1
#endif

#ifndef NODE_ROLE_MASTER
#define NODE_ROLE_MASTER 1
#endif

#ifndef CHIP_TYPE_CODE
#define CHIP_TYPE_CODE 1 // 1 = ESP32-S3, 2 = ESP32-C3
#endif

#ifndef BOOT_BTN_PIN
#define BOOT_BTN_PIN 0
#endif

// TDMA ESP-NOW cycle: 40 ms => 25 Hz per link (ideal for 0.15-10 Hz FFT)
#define TDMA_CYCLE_MS         40
#define TDMA_SLOT_MS          12

// Staggered non-blocking passive BLE scan windows with randomized interval jitter
// (avoids fixed periodic gaps like 4.5s = 0.222 Hz = 13.3 RPM inside the breathing band)
#define BLE_SCAN_ENABLED          1
#define BLE_SCAN_INTERVAL_MIN_MS  5500
#define BLE_SCAN_INTERVAL_MAX_MS  8500
#define BLE_SCAN_DURATION_MS      220

// Satellite auto-channel discovery if Master beacon is lost
#define SATELLITE_LOST_MS     3000
#define CHANNEL_HOP_DWELL_MS  220

// Satellite on-demand OTA window timeout before auto-returning to CSI mesh
#define SATELLITE_OTA_TIMEOUT_MS 180000

// Lightweight gateway ping on Master (provides Router 0->1 CSI link even with 1 node)
#define GATEWAY_PING_ENABLED  1
#define GATEWAY_PING_MS       45
