"""
app.py — Server thời gian thực nhận RSSI từ ESP32 và trả vị trí (x, y)
=======================================================================
Chức năng:
  - Kết nối Serial với ESP32 Scanner để nhận RSSI liên tục
  - Parse bảng RSSI từ dòng serial
  - Gọi PositionEstimator (kMkNN) để ước lượng vị trí
  - Cung cấp REST API (Flask) để client lấy vị trí hiện tại

API Endpoints:
  GET  /api/position     → Vị trí ước lượng hiện tại
  GET  /api/rssi         → RSSI thô hiện tại từ 4 TX
  GET  /api/status       → Trạng thái server + serial

Chạy:
  python server/app.py
"""

import os
import sys
import re
import time
import json
import threading
import serial
import serial.tools.list_ports

# Thêm thư mục gốc vào path để import src
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.searching_phase import PositionEstimator
from src.utils import load_config

try:
    from flask import Flask, jsonify, request
    HAS_FLASK = True
except ImportError:
    HAS_FLASK = False
    print("[!] Flask chưa cài. Chạy: pip install flask")
    print("[!] Server chạy ở chế độ CONSOLE only.\n")


# ═══════════════════════════════════════════════════════════
#  CẤU HÌNH
# ═══════════════════════════════════════════════════════════

cfg = load_config()
NUM_TX = cfg["ble"]["num_tx"]
TX_NAMES = cfg["ble"]["tx_names"]
SERIAL_PORT = cfg["server"]["serial_port"]
SERIAL_BAUD = cfg["server"]["serial_baudrate"]
SERVER_HOST = cfg["server"]["host"]
SERVER_PORT = cfg["server"]["port"]


# ═══════════════════════════════════════════════════════════
#  TRẠNG THÁI
# ═══════════════════════════════════════════════════════════

class ServerState:
    """Lưu trữ trạng thái hiện tại của server."""

    def __init__(self):
        self.live_rssi = [None] * NUM_TX
        self.last_position = {"x": None, "y": None}
        self.serial_connected = False
        self.last_update_time = None
        self.lock = threading.Lock()
        self.new_reading = False

    def update_rssi(self, idx: int, value: int):
        with self.lock:
            self.live_rssi[idx] = value

    def get_rssi_snapshot(self):
        with self.lock:
            return list(self.live_rssi)

    def update_position(self, pos: dict):
        with self.lock:
            self.last_position = pos
            self.last_update_time = time.time()


state = ServerState()


# ═══════════════════════════════════════════════════════════
#  SERIAL READER
# ═══════════════════════════════════════════════════════════

def parse_serial_line(line: str):
    """Parse 1 dòng serial từ bảng ESP32, cập nhật live_rssi[].

    Format:
      ║ BLE-TX-01    ║  -45    ║    ✔      ║
      ║ BLE-TX-02    ║   ---    ║    ✘      ║
      ╚══...══╝  → kết thúc bảng
    """
    if "║" in line:
        for i, name in enumerate(TX_NAMES):
            if name in line:
                parts = line.split("║")
                if len(parts) >= 3:
                    raw_col = parts[2].strip()
                    m = re.search(r"(-\d+)", raw_col)
                    if m:
                        state.update_rssi(i, int(m.group(1)))
                    else:
                        state.update_rssi(i, None)
                break

    # Kết thúc bảng → 1 reading hoàn chỉnh
    if "\u255A" in line or "Scan" in line:
        with state.lock:
            state.new_reading = True


def serial_reader_thread(port: str, baud: int):
    """Background thread — đọc serial liên tục."""
    try:
        ser = serial.Serial(port, baud, timeout=0.1)
        state.serial_connected = True
        print(f"[Serial] ✓ Kết nối thành công: {port} @ {baud}")

        buf = ""
        while state.serial_connected:
            try:
                if ser.in_waiting:
                    raw = ser.read(ser.in_waiting)
                    buf += raw.decode("utf-8", errors="replace")
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        parse_serial_line(line)
                else:
                    time.sleep(0.005)
            except Exception:
                time.sleep(0.05)

    except Exception as e:
        print(f"[Serial] ✗ Lỗi kết nối: {e}")
        state.serial_connected = False


# ═══════════════════════════════════════════════════════════
#  POSITION ESTIMATOR THREAD
# ═══════════════════════════════════════════════════════════

def position_estimator_thread(estimator: PositionEstimator):
    """Background thread — ước lượng vị trí khi có reading mới."""
    while True:
        with state.lock:
            ready = state.new_reading
            state.new_reading = False

        if ready:
            rssi = state.get_rssi_snapshot()

            # Kiểm tra đủ 4 TX
            if all(r is not None for r in rssi):
                try:
                    result = estimator.estimate_position(rssi)
                    state.update_position(result)
                    print(f"  📍 ({result['x']:.2f}, {result['y']:.2f}) m  "
                          f"| cluster {result['cluster_id']} "
                          f"| RSSI {rssi}")
                except Exception as e:
                    print(f"  [!] Lỗi ước lượng: {e}")
        else:
            time.sleep(0.01)


# ═══════════════════════════════════════════════════════════
#  FLASK API
# ═══════════════════════════════════════════════════════════

def create_app() -> "Flask":
    """Tạo Flask app với các API endpoints."""
    app = Flask(__name__)

    @app.route("/api/position", methods=["GET"])
    def get_position():
        """Lấy vị trí ước lượng hiện tại."""
        with state.lock:
            pos = dict(state.last_position)
            t = state.last_update_time
        pos["timestamp"] = t
        return jsonify(pos)

    @app.route("/api/rssi", methods=["GET"])
    def get_rssi():
        """Lấy RSSI hiện tại từ 4 TX."""
        rssi = state.get_rssi_snapshot()
        data = {TX_NAMES[i]: rssi[i] for i in range(NUM_TX)}
        return jsonify(data)

    @app.route("/api/status", methods=["GET"])
    def get_status():
        """Trạng thái server."""
        return jsonify({
            "serial_connected": state.serial_connected,
            "serial_port": SERIAL_PORT,
            "num_tx": NUM_TX,
            "last_update": state.last_update_time,
        })

    return app


# ═══════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════

def main():
    print("=" * 55)
    print("  ESP32 kMkNN Indoor Positioning — Real-Time Server")
    print("=" * 55)

    # 1. Tải mô hình
    print("\n[1] Đang tải mô hình...")
    try:
        estimator = PositionEstimator()
    except FileNotFoundError as e:
        print(f"\n[✗] {e}")
        print("[!] Hãy chạy Buildup Phase trước:")
        print("    python -m src.buildup_phase")
        return

    # 2. Khởi động serial reader
    print(f"\n[2] Đang kết nối Serial: {SERIAL_PORT}...")
    serial_t = threading.Thread(
        target=serial_reader_thread,
        args=(SERIAL_PORT, SERIAL_BAUD),
        daemon=True,
    )
    serial_t.start()
    time.sleep(1)

    # 3. Khởi động estimator thread
    print("[3] Đang khởi động estimator thread...")
    est_t = threading.Thread(
        target=position_estimator_thread,
        args=(estimator,),
        daemon=True,
    )
    est_t.start()

    # 4. Chạy Flask server
    if HAS_FLASK:
        print(f"\n[4] Đang khởi động Flask API: http://{SERVER_HOST}:{SERVER_PORT}")
        print("    GET /api/position  → Vị trí hiện tại")
        print("    GET /api/rssi      → RSSI trực tiếp")
        print("    GET /api/status    → Trạng thái server")
        print()

        app = create_app()
        app.run(host=SERVER_HOST, port=SERVER_PORT, debug=False)
    else:
        print("\n[4] Chạy ở chế độ console (không có Flask)...")
        print("    Đang theo dõi RSSI và ước lượng vị trí...\n")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n\n[✓] Server đã dừng.")


if __name__ == "__main__":
    main()
