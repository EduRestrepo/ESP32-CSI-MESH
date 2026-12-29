#pragma once
#include <pgmspace.h>

static const char MASTER_WEB_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ESP32-CSI Mesh Master (Config &amp; OTA)</title>
<style>
  body { font-family: system-ui, sans-serif; background:#070b14; color:#e6ecff; margin:0; padding:18px; }
  .box { max-width:760px; margin:0 auto; background:#0e1628; border:1px solid #1e2d4f; border-radius:12px; padding:18px; }
  h1 { margin:0 0 8px; font-size:1.25rem; color:#38bdf8; }
  h2 { margin:18px 0 8px; font-size:1rem; color:#93c5fd; border-top:1px solid #1e2d4f; padding-top:14px; }
  p { color:#8ea0c9; font-size:0.88rem; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:10px; margin:14px 0; }
  .card { background:#081020; border:1px solid #1e2d4f; border-radius:8px; padding:10px; }
  .lbl { font-size:0.73rem; color:#8ea0c9; text-transform:uppercase; }
  .val { font-size:1.08rem; font-weight:700; margin-top:4px; }
  label { display:block; margin:10px 0 4px; font-size:0.84rem; color:#9fb3db; }
  input { width:100%; box-sizing:border-box; padding:8px 10px; border-radius:8px; border:1px solid #293d6b; background:#050912; color:#fff; }
  button { margin-top:10px; background:#0ea5e9; color:#04101f; border:none; border-radius:8px; padding:9px 14px; font-weight:700; cursor:pointer; }
  button.sec { background:#1e2d4f; color:#e6ecff; margin-left:6px; }
  button.warn { background:#f59e0b; color:#04101f; margin-left:6px; }
  a.dash { display:inline-block; margin-top:6px; color:#22c55e; font-weight:600; text-decoration:none; }
  pre { background:#050912; padding:10px; border-radius:8px; overflow:auto; font-size:0.78rem; color:#93c5fd; }
  .row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
</style>
</head>
<body>
<div class="box">
  <h1>ESP32-S3 CSI Mesh Master</h1>
  <p>ESP-NOW TDMA coordinator (3 nodes) + BLE scanner + UDP telemetry bridge + OTA manager.</p>
  <a class="dash" id="dashLink" href="#" target="_blank">Open 2D RF Tomography Dashboard →</a>

  <div class="grid">
    <div class="card"><div class="lbl">Wi-Fi / Mesh Channel</div><div class="val" id="sCh">-</div></div>
    <div class="card"><div class="lbl">Active Nodes</div><div class="val" id="sNodes">-</div></div>
    <div class="card"><div class="lbl">CSI RX (Master)</div><div class="val" id="sCsi">-</div></div>
    <div class="card"><div class="lbl">UDP Packets TX</div><div class="val" id="sUdp">-</div></div>
  </div>

  <pre id="rawJson">Loading status...</pre>

  <h2>OTA Firmware Update</h2>
  <p>Upload a compiled <code>firmware.bin</code> to update the Master over HTTP, or trigger on-demand Wi-Fi OTA mode on Satellites (Node 2 / Node 3) via ESP-NOW.</p>
  <div class="row">
    <input type="file" id="otaFile" accept=".bin" style="max-width:340px">
    <button type="button" onclick="uploadOta()">Flash Master OTA (.bin)</button>
  </div>
  <div class="row" style="margin-top:8px">
    <button type="button" class="warn" onclick="triggerSatOta(2)">Wake Node 2 (S3) in OTA Mode</button>
    <button type="button" class="warn" onclick="triggerSatOta(3)">Wake Node 3 (C3) in OTA Mode</button>
  </div>
  <p id="otaMsg" style="color:#86efac"></p>

  <h2>Wi-Fi &amp; Docker Server Configuration</h2>
  <form id="cfgForm">
    <label>Wi-Fi SSID</label>
    <input name="ssid" id="fSsid" required>
    <label>Wi-Fi Password</label>
    <input name="pass" id="fPass" type="password" placeholder="(leave blank to keep current password)">
    <label>Docker Server IP (UDP)</label>
    <input name="server_ip" id="fSrvIp" required>
    <label>Docker Server UDP Port</label>
    <input name="server_port" id="fSrvPort" type="number" min="1024" max="65535" required>
    <button type="submit">Save &amp; Reboot</button>
    <button type="button" class="sec" onclick="loadStatus()">Refresh</button>
  </form>
</div>
<script>
async function loadStatus() {
  const r = await fetch('/api/status');
  const d = await r.json();
  document.getElementById('sCh').textContent = 'CH ' + d.channel + ' (' + d.sta_ip + ')';
  document.getElementById('sNodes').textContent = d.active_satellites + ' satellites + Master';
  document.getElementById('sCsi').textContent = d.csi_rx_total;
  document.getElementById('sUdp').textContent = d.udp_tx_total;
  document.getElementById('rawJson').textContent = JSON.stringify(d, null, 2);
  if (!document.getElementById('fSsid').value) {
    document.getElementById('fSsid').value = d.cfg_ssid || '';
    document.getElementById('fSrvIp').value = d.server_ip || '';
    document.getElementById('fSrvPort').value = d.server_port || 5555;
  }
  const dash = document.getElementById('dashLink');
  dash.href = 'http://' + d.server_ip + ':8095/';
  dash.textContent = 'Open 2D RF Tomography Dashboard (' + dash.href + ') →';
}

async function uploadOta() {
  const inp = document.getElementById('otaFile');
  if (!inp.files.length) return alert('Select a .bin firmware file first.');
  const fd = new FormData();
  fd.append('firmware', inp.files[0]);
  document.getElementById('otaMsg').textContent = 'Uploading firmware... do not power off.';
  const r = await fetch('/api/ota', { method: 'POST', body: fd });
  document.getElementById('otaMsg').textContent = r.ok ? 'OTA OK! Master rebooting...' : 'OTA failed!';
}

async function triggerSatOta(nodeId) {
  const r = await fetch('/api/ota/satellite?node=' + nodeId, { method: 'POST' });
  const d = await r.json();
  document.getElementById('otaMsg').textContent = d.ok
    ? `Sent ESP-NOW OTA wake command to Node ${nodeId}. It will join Wi-Fi as esp32-csi-node${nodeId}.local for 3 minutes.`
    : 'Failed to trigger satellite OTA.';
}

document.getElementById('cfgForm').onsubmit = async (e) => {
  e.preventDefault();
  const fd = new URLSearchParams(new FormData(e.target));
  await fetch('/api/config', { method:'POST', body: fd });
  alert('Configuration saved. Rebooting Master...');
};
loadStatus();
setInterval(loadStatus, 2500);
</script>
</body>
</html>
)rawliteral";

static const char SAT_OTA_WEB_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ESP32-CSI Satellite OTA</title>
<style>
  body{font-family:system-ui,sans-serif;background:#070b14;color:#e6ecff;padding:24px}
  .box{max-width:480px;margin:0 auto;background:#0e1628;border:1px solid #1e2d4f;border-radius:12px;padding:20px}
  button{background:#0ea5e9;color:#04101f;border:none;border-radius:8px;padding:10px 16px;font-weight:700;cursor:pointer;margin-top:12px}
</style>
</head>
<body>
<div class="box">
  <h2>ESP32-CSI Satellite OTA Mode</h2>
  <p>Upload a compiled <code>firmware.bin</code> or flash via PlatformIO <code>espota</code>.</p>
  <form method="POST" action="/api/ota" enctype="multipart/form-data">
    <input type="file" name="firmware" accept=".bin" required><br>
    <button type="submit">Upload &amp; Flash</button>
  </form>
</div>
</body>
</html>
)rawliteral";
