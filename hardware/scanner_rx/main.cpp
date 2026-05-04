/*
 * BLE Receiver (Scanner) — Thu RSSI từ 4 nguồn phát đồng thời
 * Board: ESP32-S3 DevKitC-1 N16R8
 *
 * ★ Chế độ 10 mẫu/giây (100ms interval)
 *   - BLE scan liên tục trên Core 0 (scan 1s, loop)
 *   - Core 1 in bảng RSSI mỗi 100ms ĐÚNG nhịp
 *   - Mỗi bảng = 1 snapshot RSSI → Python collector lấy 1 mẫu
 *   - Dùng RSSI mới nhất (lastRawRssi) cho mỗi TX
 *   - Đánh dấu fresh nếu TX gửi RSSI mới trong 100ms qua
 */

#include <Arduino.h>
#include <BLEDevice.h>
#include <BLEUtils.h>
#include <BLEScan.h>
#include <BLEAdvertisedDevice.h>

// ====== CẤU HÌNH ======
#define NUM_TX 4

const char* TX_NAMES[NUM_TX] = {
  "BLE-TX-01",
  "BLE-TX-02",
  "BLE-TX-03",
  "BLE-TX-04"
};

// ★ Chu kỳ in RSSI (ms) — 100ms = 10 mẫu/giây
#define PRINT_INTERVAL_MS   100

// Scan duration mỗi vòng (giây) — 1s ngắn, đủ bắt 4 TX
#define SCAN_DURATION       1

// Timeout mất kết nối (ms)
#define SIGNAL_TIMEOUT_MS   3000

// LED pins
#define PIN_RGB   48
#define PIN_LED    2

// ====== DỮ LIỆU CHO TỪNG NGUỒN PHÁT ======
struct TxData {
  volatile int           lastRawRssi;
  volatile bool          found;          // Đã từng nhận tín hiệu
  volatile unsigned long lastSeenMs;     // Thời điểm cuối nhận tín hiệu
  volatile bool          freshThisCycle; // ★ Đã cập nhật trong cycle 100ms này
};

TxData txData[NUM_TX];

// ====== BIẾN TOÀN CỤC ======
BLEScan *pBLEScan = nullptr;
static uint32_t printCount = 0;
static unsigned long lastPrintMs = 0;

// Tìm index TX theo tên
int findTxIndex(const char* name) {
  for (int i = 0; i < NUM_TX; i++) {
    if (strcmp(name, TX_NAMES[i]) == 0) return i;
  }
  return -1;
}

// ====== CALLBACK — Chạy từ BLE stack (Core 0) ======
class MyAdvertisedDeviceCallbacks : public BLEAdvertisedDeviceCallbacks {
  void onResult(BLEAdvertisedDevice advertisedDevice) override {
    if (!advertisedDevice.haveName()) return;

    int idx = findTxIndex(advertisedDevice.getName().c_str());
    if (idx < 0) return;

    txData[idx].lastRawRssi = advertisedDevice.getRSSI();
    txData[idx].found = true;
    txData[idx].lastSeenMs = millis();
    txData[idx].freshThisCycle = true;
  }
};

// ====== SCAN TASK — Core 0, blocking loop ======
void scanTask(void *param) {
  for (;;) {
    pBLEScan->start(SCAN_DURATION, false);
    pBLEScan->clearResults();
    delay(5);
  }
}

// ====== IN BẢNG KẾT QUẢ ======
void printRssiTable() {
  unsigned long now = millis();

  Serial.println();
  Serial.println("╔══════════════╦══════════╦═══════════╗");
  Serial.println("║   Nguồn      ║ Raw RSSI ║ Trạng thái║");
  Serial.println("╠══════════════╬══════════╬═══════════╣");

  int activeCount = 0;

  for (int i = 0; i < NUM_TX; i++) {
    bool isActive = (txData[i].found && (now - txData[i].lastSeenMs) < SIGNAL_TIMEOUT_MS);

    if (isActive) {
      activeCount++;
      Serial.printf("║ %-12s ║  %4d    ║    ✔      ║\n",
                     TX_NAMES[i], txData[i].lastRawRssi);
    } else {
      Serial.printf("║ %-12s ║   ---    ║    ✘      ║\n",
                     TX_NAMES[i]);
    }

    // Reset fresh flag cho cycle tiếp theo
    txData[i].freshThisCycle = false;
  }

  Serial.println("╚══════════════╩══════════╩═══════════╝");
  Serial.printf("  #%u | Active: %d/%d | %lus\n",
                printCount, activeCount, NUM_TX, now / 1000);
  Serial.println();

  // LED theo số nguồn
  if (activeCount == NUM_TX) {
    neopixelWrite(PIN_RGB, 0, 100, 0);   // Xanh lá = đủ 4
  } else if (activeCount > 0) {
    neopixelWrite(PIN_RGB, 100, 80, 0);  // Vàng = thiếu
  } else {
    neopixelWrite(PIN_RGB, 100, 0, 0);   // Đỏ = 0
  }
}

// ====== SETUP ======
void setup() {
  Serial.begin(115200);

  pinMode(PIN_LED, OUTPUT);
  neopixelWrite(PIN_RGB, 0, 0, 0);
  digitalWrite(PIN_LED, LOW);
  neopixelWrite(PIN_RGB, 80, 80, 0);

  delay(500);

  Serial.println();
  Serial.println("╔═══════════════════════════════════════════╗");
  Serial.println("║   BLE MULTI-SOURCE RECEIVER (RX)          ║");
  Serial.println("║   ★ 10 samples/sec (100ms interval)       ║");
  Serial.println("╚═══════════════════════════════════════════╝");
  Serial.println();

  Serial.println("Nguồn phát mục tiêu:");
  for (int i = 0; i < NUM_TX; i++) {
    Serial.printf("  [%d] %s\n", i + 1, TX_NAMES[i]);
  }
  Serial.println();
  Serial.printf("Print interval: %d ms (= %d samples/sec)\n",
                PRINT_INTERVAL_MS, 1000 / PRINT_INTERVAL_MS);
  Serial.printf("Scan duration : %d s\n", SCAN_DURATION);
  Serial.printf("Signal timeout: %d ms\n", SIGNAL_TIMEOUT_MS);
  Serial.println();
  Serial.flush();

  // Khởi tạo dữ liệu
  for (int i = 0; i < NUM_TX; i++) {
    txData[i].lastRawRssi = 0;
    txData[i].found = false;
    txData[i].lastSeenMs = 0;
    txData[i].freshThisCycle = false;
  }

  // BLE Scanner
  Serial.println("[BLE] Initializing scanner...");
  Serial.flush();
  BLEDevice::init("BLE-RX-01");
  Serial.println("[BLE] Init done.");
  Serial.flush();

  pBLEScan = BLEDevice::getScan();
  pBLEScan->setAdvertisedDeviceCallbacks(new MyAdvertisedDeviceCallbacks(), true);
  pBLEScan->setActiveScan(false);    // Passive scan
  pBLEScan->setInterval(80);         // 80 * 0.625ms = 50ms — nhanh hơn
  pBLEScan->setWindow(80);           // Window = Interval → 100% duty

  // Scan task trên Core 0
  xTaskCreatePinnedToCore(scanTask, "BLE_Scan", 4096, NULL, 1, NULL, 0);

  Serial.println("[BLE] Scanner READY! (scan Core 0, print Core 1)");
  Serial.printf(">>> Thu RSSI 10 mẫu/giây... <<<\n");
  Serial.println();
  Serial.flush();

  neopixelWrite(PIN_RGB, 0, 0, 80);
  digitalWrite(PIN_LED, HIGH);

  lastPrintMs = millis();
}

// ====== LOOP — Core 1: In bảng RSSI mỗi 100ms ======
void loop() {
  unsigned long now = millis();

  if (now - lastPrintMs >= PRINT_INTERVAL_MS) {
    lastPrintMs += PRINT_INTERVAL_MS;  // ★ Cộng dồn thay vì gán = now
                                        //   → giữ nhịp CHÍNH XÁC 100ms
    // Tránh trượt quá xa nếu bị delay
    if (now - lastPrintMs > PRINT_INTERVAL_MS * 2) {
      lastPrintMs = now;
    }

    printCount++;
    printRssiTable();
  }

  delay(1);  // Yield nhẹ, polling ~1000 Hz
}