/*
 * BLE Transmitter (TX) — Nguồn phát cho hệ thống định vị BLE
 * Board : ESP32-S3 DevKitC-1 N16R8
 *
 * ╔═══════════════════════════════════════════════════════════╗
 * ║  ĐỔI TÊN DEVICE_NAME CHO MỖI MẠCH PHÁT:                ║
 * ║    "BLE-TX-01"  "BLE-TX-02"  "BLE-TX-03"  "BLE-TX-04"   ║
 * ╚═══════════════════════════════════════════════════════════╝
 *
 * Nguyên tắc thiết kế:
 *   - KHÔNG thêm Service UUID vào advertising data (tiết kiệm
 *     không gian cho device name trong gói ADV_IND 31 bytes)
 *   - setScanResponse(false) → tên chắc chắn nằm trong ADV_IND
 *     → RX dùng passive scan vẫn đọc được tên
 *   - Advertising interval nhanh (20-50ms) → giảm collision
 *     khi có 4 TX cùng phát trên 3 kênh BLE advertising
 *   - TX power +9 dBm (max)
 */

#include <Arduino.h>
#include <BLEDevice.h>
#include <BLEUtils.h>

// ═══════════════════════════════════════
//  CHỈ CẦN ĐỔI DÒNG NÀY CHO MỖI BOARD
// ═══════════════════════════════════════
#define DEVICE_NAME   "BLE-TX-03"

// Advertising interval (đơn vị 0.625 ms)
#define ADV_MIN   32      //  20 ms
#define ADV_MAX   80      //  50 ms

// LED
#define PIN_RGB   48
#define PIN_LED    2

// ══════════ SETUP ══════════
void setup() {
  Serial.begin(115200);
  pinMode(PIN_LED, OUTPUT);
  neopixelWrite(PIN_RGB, 0, 0, 0);
  digitalWrite(PIN_LED, LOW);

  // Chờ UART / USB-CDC sẵn sàng (tối đa 2 giây)
  unsigned long t0 = millis();
  while (!Serial && (millis() - t0 < 2000)) { delay(10); }
  delay(200);

  Serial.println();
  Serial.println("=============================");
  Serial.println("   BLE TRANSMITTER (TX)");
  Serial.println("=============================");
  Serial.printf("  Name     : %s\n", DEVICE_NAME);
  Serial.printf("  Interval : %d–%d (x0.625ms)\n", ADV_MIN, ADV_MAX);
  Serial.println();

  // --- Khởi tạo BLE ---
  BLEDevice::init(DEVICE_NAME);
  BLEDevice::setPower(ESP_PWR_LVL_P9);          // +9 dBm max

  BLEAdvertising *pAdv = BLEDevice::getAdvertising();

  // ★ QUAN TRỌNG: không thêm Service UUID, không dùng Scan Response
  //   → toàn bộ tên "BLE-TX-0x" nằm gọn trong ADV_IND (31 bytes)
  //   → RX passive scan sẽ đọc được tên mà không cần gửi SCAN_REQ
  pAdv->setScanResponse(false);
  pAdv->setMinPreferred(0x00);                   // Không đề xuất connection
  pAdv->setMinInterval(ADV_MIN);
  pAdv->setMaxInterval(ADV_MAX);

  BLEDevice::startAdvertising();

  Serial.println("[TX] Advertising STARTED!");
  Serial.println();

  neopixelWrite(PIN_RGB, 0, 80, 0);             // LED xanh lá = đang phát
  digitalWrite(PIN_LED, HIGH);
}

// ══════════ LOOP ══════════
void loop() {
  // Nháy LED mỗi giây (heartbeat)
  static unsigned long tBlink = 0;
  static bool led = true;
  if (millis() - tBlink >= 1000) {
    tBlink = millis();
    led = !led;
    neopixelWrite(PIN_RGB, 0, led ? 80 : 0, 0);
    digitalWrite(PIN_LED, led);
  }

  // In trạng thái mỗi 5 giây
  static unsigned long tPrint = 0;
  if (millis() - tPrint >= 5000) {
    tPrint = millis();
    Serial.printf("[TX] %s alive | uptime %lu s\n", DEVICE_NAME, millis() / 1000);
  }
}