#include <Arduino.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <PubSubClient.h>
#include <Preferences.h>
#include <Wire.h>
#include <ArduinoJson.h>
#include <SparkFun_ATECCX08a_Arduino_Library.h>
#include <mbedtls/md.h>
#include "iot_common.h"
#include "iot_display.h"
#include "iot_provision.h"
#include "iot_ca_certs.h"

// Drone Emission Project: ESP32 link between the Pi detector and the MQTT dashboard.
// The Pi sends one JSON detection event per line over USB serial. Each event gets a seq number,
// is published to EMQX over TLS (broker certificate verified against DigiCert Global Root G2)
// and is signed with the device key in the ATECC608A. The OLED shows the link and the last alert,
// and the LEDs show its level until the next event: green info, yellow warning, red critical
// (plus a 1 s beep). Credentials are typed once over Serial and kept in NVS, never in the source.
//
// Topics:
//   drone-emission/detection      event JSON with seq added (the exact bytes that get signed)
//   drone-emission/detection/sig  {"seq":42,"alg":"ES256","sig":"<128 hex chars = r||s>"}
//   drone-emission/pubkey         <128 hex chars = X||Y>, retained: the slot 0 public key
//   drone-emission/status         "online" / "offline", retained, "offline" is the Last Will
//
// Serial: a line starting with '{' is a detection event, anything else is a command.
//   At startup: PROVISION (re-enter credentials), FORGET (erase them)
//   While running: HELP, STATUS, TEST -i|-w|-c (fake info/warning/critical event), PUBKEY,
//   PROVISION, FORGET
//
// NEVER lock the ATECC608A or burn eFuses: no writeConfigSparkFun(), lockConfig(),
// lockDataAndOTP(), lockDataSlot0(), lock() or createNewKeyPair(), and no flash encryption or
// secure boot. They are permanent and the kit board is reused. This code only reads the chip.

#define TOPIC_ROOT "drone-emission"
constexpr const char* TOPIC_EVENT  = TOPIC_ROOT "/detection";
constexpr const char* TOPIC_SIG    = TOPIC_ROOT "/detection/sig";
constexpr const char* TOPIC_PUBKEY = TOPIC_ROOT "/pubkey";
constexpr const char* TOPIC_STATUS = TOPIC_ROOT "/status";

constexpr uint16_t MQTT_PORT        = 8883;    // MQTT over TLS
constexpr uint16_t MQTT_KEEPALIVE_S = 15;
constexpr uint32_t WIFI_RETRY_MS    = 20000;
constexpr uint32_t BACKOFF_START_MS = 1000;
constexpr uint32_t BACKOFF_MAX_MS   = 30000;
constexpr size_t   MAX_LINE_LEN     = 320;     // an event from the Pi is ~200 chars
constexpr uint16_t BUZZ_HZ          = 2000;
constexpr uint32_t BUZZ_MS          = 1000;
constexpr uint32_t BUZZ_REARM_MS    = 5000;    // the Pi resends an ongoing detection every second

// ---------------- Globals ----------------
struct Credentials {
  String wifiSsid, wifiPass;
  String mqttHost;
  String mqttUser, mqttPass;
};
Credentials creds;
Preferences prefs;
constexpr const char* NVS_NAMESPACE = "drone-emission";   // NVS allows at most 15 chars

WiFiClientSecure net;     // TLS socket
PubSubClient mqtt(net);   // MQTT on top of the TLS socket
String clientId;

// Swallows the ATECC library's debug output (it prints every signature it makes)
class NullStream : public Stream {
 public:
  int available() override { return 0; }
  int read() override { return -1; }
  int peek() override { return -1; }
  size_t write(uint8_t) override { return 1; }
};
NullStream atecDebug;
ATECCX08A atecc;
bool eccSigning = false;    // true only if the chip is locked (provisioned) and we read the key
uint8_t devicePubKey[64];   // X||Y of the slot 0 key

uint32_t backoffMs   = BACKOFF_START_MS;
uint32_t lastMqttTry = 0;
uint32_t seqNo       = 0;
uint32_t pubOk = 0, pubFail = 0, sigOk = 0, sigFail = 0, badLines = 0;

// Last alert from the Pi, for the OLED
String lastAlert, lastLabel;
float lastConfidence = 0;
uint32_t lastAlertMs = 0;

// Bytes -> lowercase hex. out needs 2*len+1 chars.
void toHex(const uint8_t* data, size_t len, char* out) {
  static const char* digits = "0123456789abcdef";
  for (size_t i = 0; i < len; i++) {
    out[2 * i]     = digits[data[i] >> 4];
    out[2 * i + 1] = digits[data[i] & 0x0F];
  }
  out[2 * len] = '\0';
}

// ---------------- Credentials (NVS) ----------------
bool loadCredentials() {
  prefs.begin(NVS_NAMESPACE, true);   // read-only
  creds.wifiSsid = prefs.getString("wifi_ssid", "");
  creds.wifiPass = prefs.getString("wifi_pass", "");
  creds.mqttHost = prefs.getString("mqtt_host", "");
  creds.mqttUser = prefs.getString("mqtt_user", "");
  creds.mqttPass = prefs.getString("mqtt_pass", "");
  prefs.end();
  return creds.wifiSsid.length() > 0 && creds.mqttHost.length() > 0 &&
         creds.mqttUser.length() > 0;
}

void saveCredentials() {
  prefs.begin(NVS_NAMESPACE, false);
  prefs.putString("wifi_ssid", creds.wifiSsid);
  prefs.putString("wifi_pass", creds.wifiPass);
  prefs.putString("mqtt_host", creds.mqttHost);
  prefs.putString("mqtt_user", creds.mqttUser);
  prefs.putString("mqtt_pass", creds.mqttPass);
  prefs.end();
}

void forgetCredentials() {
  prefs.begin(NVS_NAMESPACE, false);
  prefs.clear();
  prefs.end();
  creds = Credentials();
  Serial.println("Credentials erased from NVS.");
}

void printCredentials() {
  Serial.print("  Wi-Fi SSID    : "); Serial.println(creds.wifiSsid);
  Serial.print("  Wi-Fi password: "); Serial.println(iotMasked(creds.wifiPass));
  Serial.print("  MQTT host     : "); Serial.println(creds.mqttHost);
  Serial.print("  MQTT username : "); Serial.println(creds.mqttUser);
  Serial.print("  MQTT password : "); Serial.println(iotMasked(creds.mqttPass));
}

// iotAsk, but skips event lines in case the Pi is sending while we wait for a person
String ask(const char* prompt) {
  String v;
  do { v = iotAsk(prompt); } while (v.startsWith("{"));
  return v;
}

void runProvisioning() {
  Serial.println("\n=== Provisioning ===");
  Serial.println("Values are stored in this board's NVS flash, never in the source code.");
  do { creds.wifiSsid = ask("Wi-Fi SSID:"); } while (creds.wifiSsid.length() == 0);
  creds.wifiPass = ask("Wi-Fi password (leave empty for an open network):");
  do { creds.mqttHost = iotCleanHost(ask("MQTT host (EMQX deployment address):")); } while (creds.mqttHost.length() == 0);
  do { creds.mqttUser = ask("MQTT username:"); } while (creds.mqttUser.length() == 0);
  creds.mqttPass = ask("MQTT password:");
  saveCredentials();
  Serial.println("Saved to NVS:");
  printCredentials();
}

// ---------------- Wi-Fi and MQTT over TLS ----------------
void configureMqtt() {
  net.setCACert(DIGICERT_GLOBAL_R_G2);   // the broker is accepted only if its chain ends here
  mqtt.setServer(creds.mqttHost.c_str(), MQTT_PORT);   // pointer kept: creds must stay put
  mqtt.setKeepAlive(MQTT_KEEPALIVE_S);
  mqtt.setSocketTimeout(5);
  mqtt.setBufferSize(512);   // an event, or the signature message
}

const char* mqttStateText(int s) {
  switch (s) {
    case MQTT_CONNECTION_TIMEOUT:      return "-4 CONNECTION_TIMEOUT (no answer: host/port/firewall?)";
    case MQTT_CONNECTION_LOST:         return "-3 CONNECTION_LOST (network dropped)";
    case MQTT_CONNECT_FAILED:          return "-2 CONNECT_FAILED (TCP/TLS failed: see the TLS error line)";
    case MQTT_DISCONNECTED:            return "-1 DISCONNECTED";
    case MQTT_CONNECTED:               return "0 CONNECTED";
    case MQTT_CONNECT_BAD_PROTOCOL:    return "1 BAD_PROTOCOL";
    case MQTT_CONNECT_BAD_CLIENT_ID:   return "2 BAD_CLIENT_ID";
    case MQTT_CONNECT_UNAVAILABLE:     return "3 UNAVAILABLE (broker busy)";
    case MQTT_CONNECT_BAD_CREDENTIALS: return "4 BAD_CREDENTIALS (username/password)";
    case MQTT_CONNECT_UNAUTHORIZED:    return "5 UNAUTHORIZED (credential lacks permission)";
    default:                           return "unknown";
  }
}

bool mqttConnect() {
  if (!mqtt.connect(clientId.c_str(), creds.mqttUser.c_str(), creds.mqttPass.c_str(),
                    TOPIC_STATUS, 1, true, "offline")) {
    // A certificate that doesn't chain to our root shows up here as an X509 error
    char err[128];
    int code = net.lastError(err, sizeof err);
    if (code != 0) Serial.printf("TLS error %d: %s\n", code, err);
    return false;
  }
  mqtt.publish(TOPIC_STATUS, "online", true);
  if (eccSigning) {
    char hex[129];
    toHex(devicePubKey, 64, hex);
    mqtt.publish(TOPIC_PUBKEY, hex, true);   // retained, so a verifier can find it
  }
  return true;
}

// Prints why Wi-Fi failed, once per reason (the stack retries on its own and would repeat it)
uint8_t wifiLastReason = 0;
void onWiFiDisconnected(WiFiEvent_t, WiFiEventInfo_t info) {
  const uint8_t r = info.wifi_sta_disconnected.reason;
  if (r == wifiLastReason) return;
  wifiLastReason = r;
  Serial.printf("Wi-Fi: failed, reason %u %s\n", r, WiFi.disconnectReasonName((wifi_err_reason_t)r));
}

void maintainWiFi() {
  static uint32_t lastBegin = 0;
  static bool started = false, wasUp = false;
  const bool up = (WiFi.status() == WL_CONNECTED);
  if (up) wifiLastReason = 0;
  if (up && !wasUp) Serial.printf("Wi-Fi: connected, IP %s\n", WiFi.localIP().toString().c_str());
  if (!up && wasUp) Serial.println("Wi-Fi: connection lost");
  wasUp = up;
  if (!up && (!started || millis() - lastBegin >= WIFI_RETRY_MS)) {
    started = true;
    lastBegin = millis();
    Serial.printf("Wi-Fi: connecting to %s\n", creds.wifiSsid.c_str());
    WiFi.begin(creds.wifiSsid.c_str(), creds.wifiPass.c_str());
  }
}

void maintainMqtt() {
  if (WiFi.status() != WL_CONNECTED || mqtt.connected()) return;
  const uint32_t now = millis();
  if (now - lastMqttTry < backoffMs) return;
  lastMqttTry = now;
  if (mqttConnect()) {
    Serial.printf("MQTT: connected to %s, broker certificate verified\n", creds.mqttHost.c_str());
    backoffMs = BACKOFF_START_MS;
  } else {
    backoffMs = std::min<uint32_t>(backoffMs * 2, BACKOFF_MAX_MS) + (millis() % 500);
    Serial.printf("MQTT: failed, state %s, retry in %.1f s\n", mqttStateText(mqtt.state()), backoffMs / 1000.0f);
  }
}

// ---------------- Device key on the ATECC608A (read-only use) ----------------
void initSecureElement() {
  if (!atecc.begin(IoTPins::ATECC608A_ADDR, Wire, atecDebug)) {
    Serial.println("ATECC608A not found at 0x60 (check the Qwiic cable), events will be unsigned");
    return;
  }
  // A read: it changes nothing. If the chip isn't locked, report it and leave it alone.
  if (!atecc.readConfigZone(false)) {
    Serial.println("ATECC608A: could not read the config zone, events will be unsigned");
    return;
  }
  if (!atecc.configLockStatus || !atecc.dataOTPLockStatus) {
    Serial.println("ATECC608A NOT PROVISIONED (do not lock it yourself), events will be unsigned");
    return;
  }
  char sn[2 * SERIAL_NUMBER_SIZE + 1];
  toHex(atecc.serialNumber, SERIAL_NUMBER_SIZE, sn);
  Serial.printf("ATECC608A %s: config locked, data/OTP locked, slot 0 %s\n", sn,
                atecc.slot0LockStatus ? "locked" : "unlocked");
  // Computes the public half of the slot 0 key. The private key never leaves the chip.
  if (!atecc.generatePublicKey(0, false)) {
    Serial.println("ATECC608A: could not read the slot 0 public key, events will be unsigned");
    return;
  }
  memcpy(devicePubKey, atecc.publicKey64Bytes, sizeof devicePubKey);
  char hex[129];
  toHex(devicePubKey, sizeof devicePubKey, hex);
  Serial.printf("Device public key (P-256, X||Y, slot 0): %s\n", hex);
  eccSigning = true;
}

// Signs SHA-256 of the exact payload bytes with the slot 0 key. sigHex needs 129 chars.
bool signPayload(const char* payload, char* sigHex) {
  uint8_t digest[32];
  if (mbedtls_md(mbedtls_md_info_from_type(MBEDTLS_MD_SHA256),
                 (const uint8_t*)payload, strlen(payload), digest) != 0) return false;
  if (!atecc.createSignature(digest, 0)) return false;
  toHex(atecc.signature, 64, sigHex);   // r||s
  return true;
}

// ---------------- LEDs and buzzer ----------------
// Green info, yellow warning, red critical, all off for anything else. Stays until the next event.
void showAlertLeds(const String& alert) {
  digitalWrite(IoTPins::LED_3, alert == "INFO");
  digitalWrite(IoTPins::LED_2, alert == "WARNING");
  digitalWrite(IoTPins::LED_1, alert == "CRITICAL");
}

// ---------------- Detection events ----------------
// Publishes one event line from the Pi with a seq number added, then its signature
void handleEvent(const String& line) {
  JsonDocument doc;
  if (deserializeJson(doc, line) || !doc["type"].is<const char*>()) {
    badLines++;
    Serial.println("ERR not a valid event line");
    return;
  }
  String alert = doc["alert"] | "?";
  alert.toUpperCase();
  // Beep once when a critical detection starts, not on every resend of it
  if (alert == "CRITICAL" && (lastAlert != "CRITICAL" || millis() - lastAlertMs > BUZZ_REARM_MS))
    tone(IoTPins::BUZZER, BUZZ_HZ, BUZZ_MS);
  showAlertLeds(alert);
  lastAlert = alert;
  lastLabel = doc["label"] | "?";
  lastConfidence = doc["confidence"] | 0.0f;
  lastAlertMs = millis();

  if (!mqtt.connected()) {
    pubFail++;
    Serial.println("PUB SKIPPED (not connected to the broker)");
    return;
  }
  doc["seq"] = ++seqNo;
  char payload[MAX_LINE_LEN + 32];
  if (measureJson(doc) >= sizeof payload) {
    badLines++;
    Serial.println("ERR event too long");
    return;
  }
  serializeJson(doc, payload);
  if (!mqtt.publish(TOPIC_EVENT, payload)) {
    pubFail++;
    Serial.printf("PUB FAILED %s\n", payload);
    return;
  }
  pubOk++;
  Serial.printf("PUB %s\n", payload);

  if (!eccSigning) return;
  char sigHex[129];
  if (!signPayload(payload, sigHex)) {
    sigFail++;
    Serial.println("SIG FAILED (ATECC608A did not sign)");
    return;
  }
  char sigMsg[200];
  snprintf(sigMsg, sizeof sigMsg, "{\"seq\":%lu,\"alg\":\"ES256\",\"sig\":\"%s\"}",
           (unsigned long)seqNo, sigHex);
  mqtt.publish(TOPIC_SIG, sigMsg);
  sigOk++;
}

// ---------------- OLED ----------------
String ago(uint32_t s) {
  if (s < 60) return String(s) + "s";
  if (s < 3600) return String(s / 60) + "m";
  return String(s / 3600) + "h";
}

void drawStatus() {
  const char* link = WiFi.status() != WL_CONNECTED ? "WiFi down"
                   : !mqtt.connected()             ? "MQTT retrying"
                   : eccSigning                    ? "Online, signing"
                                                   : "Online, unsigned";
  if (lastAlert.length() == 0) {
    iotDisplayLines("Drone Emission", link, "No alerts yet");
    return;
  }
  iotDisplayLines("Drone Emission", link,
                  lastAlert + " " + String(lroundf(lastConfidence * 100)) + "% " +
                      ago((millis() - lastAlertMs) / 1000) + " ago",
                  lastLabel);
}

// ---------------- Serial: events and commands ----------------
// A fake event shaped like the Pi's, for testing without it
void sendTestEvent(const char* alert, const char* label, float confidence) {
  char line[256];
  snprintf(line, sizeof line,
           "{\"type\":\"detection\",\"ts\":\"2026-11-13T14:32:05Z\",\"alert\":\"%s\",\"label\":\"%s\","
           "\"confidence\":%.2f,\"rssi_dbm\":-58.0,\"center_mhz\":2440.0,\"bw_mhz\":2.0,\"duration_ms\":100.0}",
           alert, label, confidence);
  handleEvent(line);
}

void printHelp() {
  Serial.println("Commands: HELP | STATUS | TEST -i|-w|-c | PUBKEY | PROVISION | FORGET");
}

void printStatus() {
  Serial.printf("Client id %s\n", clientId.c_str());
  printCredentials();
  Serial.printf("  Wi-Fi: %s, MQTT: %s\n", WiFi.status() == WL_CONNECTED ? "connected" : "down",
                mqttStateText(mqtt.state()));
  Serial.printf("  TLS CA: DigiCert Global Root G2, signing: %s\n",
                eccSigning ? "ATECC608A slot 0" : "off");
  Serial.printf("  events published %lu, failed %lu, signed %lu, sign failed %lu, bad lines %lu\n",
                (unsigned long)pubOk, (unsigned long)pubFail, (unsigned long)sigOk,
                (unsigned long)sigFail, (unsigned long)badLines);
}

void goOfflineCleanly() {
  if (mqtt.connected()) {
    mqtt.publish(TOPIC_STATUS, "offline", true);
    mqtt.disconnect();
  }
}

void handleCommand(String line) {
  line.toUpperCase();
  if (line.length() == 0) return;
  if (line == "HELP")   { printHelp(); return; }
  if (line == "STATUS") { printStatus(); return; }
  if (line == "TEST -I") { sendTestEvent("info", "BT-like", 0.60f); return; }
  if (line == "TEST -W") { sendTestEvent("warning", "wideband/video-downlink-like", 0.60f); return; }
  if (line == "TEST -C" || line == "TEST") { sendTestEvent("critical", "FHSS/control-link-like", 0.82f); return; }
  if (line == "PUBKEY") {
    if (!eccSigning) { Serial.println("ERR no device key (chip missing or not provisioned)"); return; }
    char hex[129];
    toHex(devicePubKey, 64, hex);
    Serial.println(hex);
    return;
  }
  if (line == "FORGET") { goOfflineCleanly(); forgetCredentials(); Serial.println("Rebooting..."); ESP.restart(); return; }
  if (line == "PROVISION") { goOfflineCleanly(); runProvisioning(); Serial.println("Rebooting..."); ESP.restart(); return; }
  Serial.println("ERR unknown command. Type HELP");
}

// Collects Serial input into lines without blocking, so Wi-Fi and MQTT keep running in loop()
void pollSerial() {
  static String buf;
  static bool tooLong = false;
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      buf.trim();
      if (tooLong) { badLines++; Serial.println("ERR line too long, dropped"); }
      else if (buf.startsWith("{")) handleEvent(buf);
      else handleCommand(buf);
      buf = "";
      tooLong = false;
      continue;
    }
    if (buf.length() < MAX_LINE_LEN) buf += c;
    else tooLong = true;
  }
}

// ---------------- Main ----------------
void setup() {
  Serial.setRxBufferSize(4096); // holds the Pi's events while a TLS connect blocks the loop
  iotStartSerial();
  Serial.println("\nDrone Emission Project");
  iotInitI2C(); // default 100 kHz: the ATECC608A wake-up pulse relies on it
  iotInitSPI();
  iotInitDisplay();
  iotDisplayLines("Drone Emission", "Starting...");
  for (uint8_t pin : {IoTPins::LED_1, IoTPins::LED_2, IoTPins::LED_3}) pinMode(pin, OUTPUT);
  initSecureElement();

  // Client id from the board-specific half of the factory MAC. EMQX drops the older of two
  // sessions with the same id, so it has to be unique per board.
  char idbuf[32];
  snprintf(idbuf, sizeof idbuf, "drone-emission-%06lX", (unsigned long)(ESP.getEfuseMac() >> 24));
  clientId = idbuf;

  Serial.println("Type PROVISION (new credentials) or FORGET (erase) within 3 s...");
  iotDisplayLines("Drone Emission", "PROVISION/FORGET?", "(3 s, Serial)");
  String cmd = iotReadLine(3000);
  cmd.toUpperCase();
  if (cmd == "FORGET") forgetCredentials();
  bool haveCreds = loadCredentials();
  if (cmd == "PROVISION" || !haveCreds) {
    if (!haveCreds) Serial.println("No credentials in NVS yet.");
    iotDisplayLines("Drone Emission", "Provisioning:", "use Serial Monitor");
    runProvisioning();
  } else {
    Serial.printf("Credentials loaded from NVS (Wi-Fi %s, broker %s)\n",
                  creds.wifiSsid.c_str(), creds.mqttHost.c_str());
  }

  WiFi.mode(WIFI_STA);
  WiFi.onEvent(onWiFiDisconnected, ARDUINO_EVENT_WIFI_STA_DISCONNECTED);
  configureMqtt();
  printHelp();
}

void loop() {
  pollSerial();
  maintainWiFi();
  maintainMqtt();
  mqtt.loop();
  static uint32_t lastDraw = 0;
  if (iotEvery(1000, lastDraw)) drawStatus();
}
