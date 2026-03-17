/**
 * bambu.js — Bambu Lab A1 Printer Connection Module
 * 
 * Communicates with the printer via:
 *   - MQTT over TLS (port 8883) for commands and status
 *   - FTP (port 21) for file uploads
 * 
 * No npm dependencies — uses only Node.js built-ins.
 * 
 * Usage:
 *   const bambu = require('./bambu');
 *   await bambu.startPrint('./output.3mf');
 */

'use strict';

const tls   = require('tls');
const net   = require('net');
const fs    = require('fs');
const path  = require('path');

// Load config
const CONFIG_PATH = path.join(__dirname, 'bambu.config.json');
function getConfig() {
  return JSON.parse(fs.readFileSync(CONFIG_PATH, 'utf8'));
}

// ─────────────────────────────────────────────────────────────────────────────
// MQTT v3.1.1 packet builder (minimal implementation for Bambu protocol)
// ─────────────────────────────────────────────────────────────────────────────

function mqttEncode(str) {
  const buf = Buffer.from(str, 'utf8');
  const len = Buffer.allocUnsafe(2);
  len.writeUInt16BE(buf.length);
  return Buffer.concat([len, buf]);
}

function buildConnect(clientId, username, password) {
  const protocolName = mqttEncode('MQTT');
  const protocolLevel = Buffer.from([0x04]);            // v3.1.1
  const connectFlags  = Buffer.from([0xC2]);            // username + password + clean session
  const keepAlive     = Buffer.from([0x00, 0x3C]);      // 60s

  const clientIdBuf   = mqttEncode(clientId);
  const usernameBuf   = mqttEncode(username);
  const passwordBuf   = mqttEncode(password);

  const payload = Buffer.concat([
    protocolName, protocolLevel, connectFlags, keepAlive,
    clientIdBuf, usernameBuf, passwordBuf
  ]);

  const header = Buffer.from([0x10]);
  const remaining = encodeRemainingLength(payload.length);
  return Buffer.concat([header, remaining, payload]);
}

function buildPublish(topic, message) {
  const topicBuf  = mqttEncode(topic);
  const msgBuf    = Buffer.from(JSON.stringify(message), 'utf8');
  const header    = Buffer.from([0x30]);                // PUBLISH, QoS 0
  const remaining = encodeRemainingLength(topicBuf.length + msgBuf.length);
  return Buffer.concat([header, remaining, topicBuf, msgBuf]);
}

function buildSubscribe(topic, packetId = 1) {
  const topicBuf  = mqttEncode(topic);
  const qos       = Buffer.from([0x00]);
  const pid       = Buffer.allocUnsafe(2);
  pid.writeUInt16BE(packetId);
  const payload   = Buffer.concat([pid, topicBuf, qos]);
  const header    = Buffer.from([0x82]);                // SUBSCRIBE, QoS 1
  const remaining = encodeRemainingLength(payload.length);
  return Buffer.concat([header, remaining, payload]);
}

function buildPingReq() { return Buffer.from([0xC0, 0x00]); }

function encodeRemainingLength(len) {
  const bytes = [];
  do {
    let byte = len % 128;
    len = Math.floor(len / 128);
    if (len > 0) byte |= 0x80;
    bytes.push(byte);
  } while (len > 0);
  return Buffer.from(bytes);
}

// ─────────────────────────────────────────────────────────────────────────────
// MQTT Connection
// ─────────────────────────────────────────────────────────────────────────────

const MQTT_PORT = 8883;

/**
 * Connect to Bambu printer via MQTT over TLS.
 * Returns a connection object with a `publish` method and `onMessage` callback.
 */
function connectMQTT() {
  return new Promise((resolve, reject) => {
    const cfg       = getConfig();
    const { ip, serial, accessCode } = cfg.printer;

    if (!ip || ip === 'YOUR_PRINTER_IP_HERE') {
      reject(new Error('Printer IP not configured. Edit bambu.config.json and set printer.ip'));
      return;
    }

    const clientId  = `voxelit_${Date.now()}`;
    const socket    = tls.connect({
      host: ip,
      port: MQTT_PORT,
      rejectUnauthorized: false           // Bambu uses self-signed cert
    });

    let connected  = false;
    let pingTimer;
    const messageHandlers = [];

    socket.on('secureConnect', () => {
      console.log(`[Bambu MQTT] TLS connected to ${ip}:${MQTT_PORT}`);
      socket.write(buildConnect(clientId, 'bblp', accessCode));
    });

    socket.on('data', (data) => {
      const packetType = (data[0] >> 4);

      // CONNACK (0x20)
      if (packetType === 2 && !connected) {
        const returnCode = data[3];
        if (returnCode !== 0) {
          reject(new Error(`MQTT CONNACK error code: ${returnCode}. Check access code.`));
          return;
        }
        connected = true;
        console.log('[Bambu MQTT] Connected and authenticated ✓');

        // Keep-alive ping every 30s
        pingTimer = setInterval(() => {
          if (!socket.destroyed) socket.write(buildPingReq());
        }, 30000);

        const conn = {
          publish(topic, message) {
            return new Promise((res, rej) => {
              const pkt = buildPublish(topic, message);
              socket.write(pkt, (err) => err ? rej(err) : res());
            });
          },
          subscribe(topic) {
            return new Promise((res) => {
              socket.write(buildSubscribe(topic));
              res();
            });
          },
          onMessage(handler) { messageHandlers.push(handler); },
          disconnect() {
            clearInterval(pingTimer);
            socket.destroy();
          },
          serial
        };
        resolve(conn);
      }

      // PUBLISH received (0x30)
      if (packetType === 3) {
        try {
          const topicLen = data.readUInt16BE(2);
          const topic    = data.slice(4, 4 + topicLen).toString('utf8');
          const payload  = data.slice(4 + topicLen).toString('utf8');
          const msg      = JSON.parse(payload);
          messageHandlers.forEach(h => h(topic, msg));
        } catch (_) { /* non-JSON status frames */ }
      }
    });

    socket.on('error', (err) => {
      if (!connected) reject(err);
      else console.error('[Bambu MQTT] Error:', err.message);
    });

    socket.on('close', () => {
      clearInterval(pingTimer);
      console.log('[Bambu MQTT] Connection closed');
    });

    setTimeout(() => {
      if (!connected) reject(new Error('MQTT connection timeout (10s). Is the printer on the same network?'));
    }, 10000);
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// FTP File Upload
// ─────────────────────────────────────────────────────────────────────────────

const FTP_PORT = 21;

/**
 * Upload a file to the Bambu A1 printer's /local/ directory via FTP.
 * @param {string} localFilePath  - Path to the .3mf file on this machine
 * @returns {Promise<string>}     - Remote filename uploaded
 */
function uploadViaFTP(localFilePath) {
  return new Promise((resolve, reject) => {
    const cfg       = getConfig();
    const { ip, serial, accessCode } = cfg.printer;

    if (!ip || ip === 'YOUR_PRINTER_IP_HERE') {
      reject(new Error('Printer IP not configured. Edit bambu.config.json and set printer.ip'));
      return;
    }

    const remoteFile = path.basename(localFilePath);
    const fileData   = fs.readFileSync(localFilePath);
    let dataSocket   = null;
    let dataPort, dataIp;

    console.log(`[Bambu FTP] Connecting to ${ip}:${FTP_PORT}`);
    const ctrl = net.createConnection(FTP_PORT, ip);
    let buffer = '';

    function send(cmd) {
      console.log(`[FTP >>] ${cmd}`);
      ctrl.write(cmd + '\r\n');
    }

    function handleResponse(code, text) {
      console.log(`[FTP <<] ${code} ${text}`);

      if (code === 220) { send(`USER bblp`); return; }
      if (code === 331) { send(`PASS ${accessCode}`); return; }
      if (code === 230) { send('TYPE I'); return; }           // Binary mode
      if (code === 200 && text.includes('binary')) {
        send('PASV'); return;
      }
      if (code === 227) {
        // Parse PASV response: (h1,h2,h3,h4,p1,p2)
        const m = text.match(/\((\d+),(\d+),(\d+),(\d+),(\d+),(\d+)\)/);
        if (!m) { reject(new Error('Could not parse PASV response')); return; }
        dataIp   = `${m[1]}.${m[2]}.${m[3]}.${m[4]}`;
        dataPort = parseInt(m[5]) * 256 + parseInt(m[6]);

        dataSocket = net.createConnection(dataPort, dataIp, () => {
          send(`STOR /local/${remoteFile}`);
        });
        dataSocket.on('error', reject);
        return;
      }
      if (code === 150) {
        // Server ready to receive — write the file
        dataSocket.write(fileData);
        dataSocket.end();
        return;
      }
      if (code === 226) {
        // Transfer complete
        send('QUIT');
        resolve(remoteFile);
        return;
      }
      if (code === 221) { ctrl.destroy(); return; }
      if (code >= 400) {
        reject(new Error(`FTP error ${code}: ${text}`));
        ctrl.destroy();
      }
    }

    ctrl.on('data', (chunk) => {
      buffer += chunk.toString();
      const lines = buffer.split('\r\n');
      buffer = lines.pop();
      lines.forEach(line => {
        const m = line.match(/^(\d{3})[- ](.*)/);
        if (m) handleResponse(parseInt(m[1]), m[2]);
      });
    });

    ctrl.on('error', reject);
    ctrl.on('close', () => { if (dataSocket && !dataSocket.destroyed) dataSocket.destroy(); });

    setTimeout(() => reject(new Error('FTP timeout')), 30000);
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// Print Command
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Tell the Bambu A1 to start printing a file already on its local storage.
 * @param {string} filename - The .3mf filename (without path) on the printer
 */
async function startPrint(filename) {
  const conn = await connectMQTT();
  const cfg  = getConfig();
  const { serial } = cfg.printer;
  const topic = `device/${serial}/request`;

  const command = {
    print: {
      sequence_id: String(Date.now()),
      command:     'project_file',
      param:       'Metadata/plate_1.gcode',
      url:         `ftp://local/${filename}`,
      subtask_name:filename,
      task_id:     '0',
      subtask_id:  '0',
      project_id:  '0',
      profile_id:  '0',
      md5:         '',
      timelapse:   false,
      bed_leveling:true,
      flow_cali:   false,
      vibration_cali: true,
      layer_inspect:  false,
      use_ams:     false
    }
  };

  console.log(`[Bambu] Sending print command for file: ${filename}`);
  await conn.publish(topic, command);
  conn.disconnect();
  console.log('[Bambu] Print command sent ✓');
}

/**
 * Control an active print (pause, resume, stop).
 * @param {string} cmd - 'pause', 'resume', or 'stop'
 */
async function controlPrint(cmd) {
  if (!['pause', 'resume', 'stop'].includes(cmd)) return;
  const conn = await connectMQTT();
  const cfg  = getConfig();
  const { serial } = cfg.printer;
  const topic = `device/${serial}/request`;

  const command = {
    print: {
      sequence_id: String(Date.now()),
      command: cmd
    }
  };

  console.log(`[Bambu] Sending control command: ${cmd}`);
  await conn.publish(topic, command);
  conn.disconnect();
  console.log(`[Bambu] ${cmd} command sent ✓`);
}

// ─────────────────────────────────────────────────────────────────────────────
// Printer Status
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Get the current printer status.
 * Resolves with the latest status message within 5 seconds.
 */
async function getStatus() {
  const cfg  = getConfig().printer;

  if (!cfg.ip || cfg.ip === 'YOUR_PRINTER_IP_HERE') {
    return { online: false, reason: 'IP not configured' };
  }

  return new Promise(async (resolve) => {
    let resolved = false;
    try {
      const conn = await connectMQTT();
      const { serial } = conn;

      conn.subscribe(`device/${serial}/report`);
      conn.onMessage((topic, msg) => {
        if (!resolved) {
          resolved = true;
          conn.disconnect();
          resolve({
            online:    true,
            state:     msg?.print?.gcode_state || 'unknown',
            progress:  msg?.print?.mc_percent  || 0,
            file:      msg?.print?.subtask_name || '',
            nozzleTemp:msg?.print?.nozzle_temper || 0,
            bedTemp:   msg?.print?.bed_temper    || 0
          });
        }
      });
    } catch (err) {
      resolve({ online: false, reason: err.message });
    }

    setTimeout(() => {
      if (!resolved) {
        resolved = true;
        resolve({ online: false, reason: 'No status received within 5s' });
      }
    }, 5000);
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// Slicing Helper
// ─────────────────────────────────────────────────────────────────────────────

const { execFile } = require('child_process');
const os = require('os');

/**
 * Slice an STL file to .3mf using Bambu Studio CLI.
 * @param {string} stlPath    - Absolute path to the .stl file
 * @param {string} outputDir  - Directory for the output .3mf
 * @returns {Promise<string>} - Path to generated .3mf file
 */
function sliceSTL(stlPath, outputDir) {
  return new Promise((resolve, reject) => {
    const cfg = getConfig();
    const bambuCLI = cfg.slicing.bambuStudioPath;

    if (!fs.existsSync(bambuCLI)) {
      reject(new Error(
        `Bambu Studio not found at: ${bambuCLI}\n` +
        'Install Bambu Studio from https://bambulab.com/en/download/studio\n' +
        'or update bambuStudioPath in bambu.config.json'
      ));
      return;
    }

    const outputName = path.basename(stlPath, '.stl') + '_voxelit.3mf';
    const outputPath = path.join(outputDir, outputName);

    const args = [
      '--slice', '0',
      '--export-3mf', outputPath,
      stlPath
    ];

    console.log(`[Slicer] Running: ${bambuCLI} ${args.join(' ')}`);

    execFile(bambuCLI, args, { timeout: 120000 }, (err, stdout, stderr) => {
      if (err) {
        console.error('[Slicer] stderr:', stderr);
        reject(new Error(`Slicing failed: ${err.message}`));
        return;
      }
      if (!fs.existsSync(outputPath)) {
        reject(new Error(`Slicing completed but output file not found: ${outputPath}`));
        return;
      }
      console.log(`[Slicer] Output: ${outputPath}`);
      resolve(outputPath);
    });
  });
}

module.exports = { connectMQTT, uploadViaFTP, startPrint, controlPrint, getStatus, sliceSTL };
