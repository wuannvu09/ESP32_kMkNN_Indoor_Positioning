"""
BLE RSSI Data Collector — Thu dữ liệu training vị trí
=====================================================
Chương trình tkinter kết nối Serial với ESP32 RX,
hiển thị bản đồ ảo cho phép chọn ĐIỂM (góc ô), thu n mẫu RSSI
từ 4 nguồn BLE-TX và xuất ra data.csv.

Bản đồ hình chữ L (ô):
  - Hình chữ nhật chính: 17 cột × 13 hàng
  - Phần mở rộng:        5 cột × 2 hàng  (cột 11-15, hàng 13-14)

Hệ tọa độ (mét):
  - Gốc (0, 0) ở góc trên cùng bên phải = grid point (17, 0)
  - Mỗi ô = 0.60 m × 0.60 m
  - x tăng sang TRÁI,  y tăng xuống DƯỚI
"""

import tkinter as tk
from tkinter import ttk, messagebox
import serial
import serial.tools.list_ports
import threading
import csv
import os
import re
import time
import math
import json


# ═══════════════════════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════════════════════
NUM_TX = 4
TX_LABELS = ["TX-01", "TX-02", "TX-03", "TX-04"]
TX_FULL_NAMES = ["BLE-TX-01", "BLE-TX-02", "BLE-TX-03", "BLE-TX-04"]

CELL_SIZE = 38          # pixel per cell
CELL_M = 0.60           # mét per cell
ORIGIN_COL = 17         # cột grid của gốc tọa độ (góc phải trên)
MARGIN = 28             # pixel margin cho nhãn trục
POINT_RADIUS = 5        # bán kính chấm điểm (px)

CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "collector_cache.json")

# Colours
BG           = "#0f0f1a"
PANEL_BG     = "#161625"
CELL_NORMAL  = "#1a1a2e"
CELL_HOVER   = "#33335a"
GRID_COLOR   = "#0d0d18"
ACCENT       = "#00b4d8"
TEXT         = "#d4d4d4"
GREEN        = "#51cf66"
RED          = "#ff6b6b"
YELLOW       = "#ffd43b"

PT_NORMAL    = "#4a4a6a"
PT_HOVER     = "#8888bb"
PT_SELECT    = "#00b4d8"
PT_DATA      = "#2d9e5a"
PT_ACTIVE    = "#e63946"


# ═══════════════════════════════════════════════════════════
#  MAP DEFINITION
# ═══════════════════════════════════════════════════════════
def build_map_cells():
    """Trả về set các (col, row) ô hợp lệ."""
    cells = set()
    for r in range(13):
        for c in range(17):
            cells.add((c, r))
    for r in range(13, 15):
        for c in range(11, 16):
            cells.add((c, r))
    return cells


def build_map_points(cells):
    """Trả về set các (i, j) điểm giao hợp lệ (góc ô)."""
    points = set()
    for (c, r) in cells:
        points.add((c, r))
        points.add((c + 1, r))
        points.add((c, r + 1))
        points.add((c + 1, r + 1))
    return points


def grid_to_meters(i, j):
    """Chuyển grid point (i, j) → toạ độ mét.  Gốc (0,0) = grid (17, 0)."""
    x = round((ORIGIN_COL - i) * CELL_M, 2)
    y = round(j * CELL_M, 2)
    return x, y


# ═══════════════════════════════════════════════════════════
#  CACHE
# ═══════════════════════════════════════════════════════════
def load_cache():
    """Load cache từ file JSON. Trả về dict {"point_counts": {"i,j": n}, ...}."""
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            pass
    return {"point_counts": {}}


def save_cache(data: dict):
    """Ghi cache ra file JSON."""
    try:
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except IOError:
        pass


# ═══════════════════════════════════════════════════════════
#  MAIN APPLICATION
# ═══════════════════════════════════════════════════════════
class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("BLE RSSI Data Collector — Positioning Training")
        self.root.configure(bg=BG)
        self.root.minsize(1100, 700)

        # --- state ---
        self.map_cells = build_map_cells()
        self.map_points = build_map_points(self.map_cells)

        self.point_ids = {}         # (i,j) → canvas oval id
        self.selected_point = None  # (i,j)
        self.points_with_data = set()
        self.point_sample_counts = {}  # (i,j) → tổng số mẫu đã thu (tích lũy)
        self.hovered_point = None

        self.ser = None
        self.serial_running = False
        self.serial_thread = None
        self.lock = threading.Lock()

        self.live_rssi = [None] * NUM_TX
        self.rssi_queue = []       # Queue các snapshot RSSI hoàn chỉnh

        self.recording = False
        self.record_target = 0
        self.record_count = 0
        self.session_data = []

        # --- load cache ---
        self._load_cache()

        # --- build UI ---
        self._build_ui()
        self._tick()

    # ───────────────────── UI BUILD ─────────────────────
    def _build_ui(self):
        top = tk.Frame(self.root, bg=BG)
        top.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # == LEFT: map ==
        left = tk.Frame(top, bg=BG)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        tk.Label(left, text="🗺  BẢN ĐỒ THU DỮ LIỆU  (chọn điểm — góc ô)",
                 bg=BG, fg=ACCENT, font=("Segoe UI", 13, "bold")
                 ).pack(anchor=tk.W, pady=(0, 4))

        max_i = max(i for i, j in self.map_points)   # 17
        max_j = max(j for i, j in self.map_points)   # 15
        cw = 2 * MARGIN + max_i * CELL_SIZE
        ch = 2 * MARGIN + max_j * CELL_SIZE

        self.canvas = tk.Canvas(left, width=cw, height=ch,
                                bg=GRID_COLOR, highlightthickness=1,
                                highlightbackground=ACCENT)
        self.canvas.pack(padx=4, pady=4)
        self._draw_map()

        self.canvas.bind("<Button-1>", self._click)
        self.canvas.bind("<Motion>",   self._hover)

        # Hover coordinate label
        self.lbl_hover = tk.Label(
            left, text="Di chuột lên điểm để xem tọa độ  •  Gốc (0, 0) = góc phải trên  •  Đơn vị: mét",
            bg=BG, fg="#666", font=("Segoe UI", 9))
        self.lbl_hover.pack(anchor=tk.W)

        # == RIGHT: controls ==
        right = tk.Frame(top, bg=PANEL_BG, width=310)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(8, 0))
        right.pack_propagate(False)

        px = 14

        # ── Serial ──
        self._section(right, "⚡  KẾT NỐI SERIAL")

        sf = tk.Frame(right, bg=PANEL_BG)
        sf.pack(fill=tk.X, padx=px, pady=2)

        tk.Label(sf, text="Port:", bg=PANEL_BG, fg=TEXT,
                 font=("Segoe UI", 10)).pack(side=tk.LEFT)
        self.com_var = tk.StringVar()
        self.com_cb = ttk.Combobox(sf, textvariable=self.com_var,
                                    width=9, state="readonly")
        self.com_cb.pack(side=tk.LEFT, padx=4)
        self._refresh_ports()

        tk.Button(sf, text="⟳", command=self._refresh_ports,
                  bg="#333", fg="white", relief=tk.FLAT, width=3,
                  font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=2)

        self.btn_conn = tk.Button(sf, text="Kết nối", command=self._toggle_conn,
                                  bg="#2d6a4f", fg="white", relief=tk.FLAT,
                                  font=("Segoe UI", 10, "bold"), width=8)
        self.btn_conn.pack(side=tk.LEFT, padx=4)

        self.lbl_conn = tk.Label(right, text="● Chưa kết nối",
                                 bg=PANEL_BG, fg=RED, font=("Segoe UI", 9))
        self.lbl_conn.pack(padx=px, anchor=tk.W)

        self._sep(right)

        # ── RSSI live ──
        self._section(right, "📡  RSSI TRỰC TIẾP")

        self.lbl_rssi = []
        for i in range(NUM_TX):
            f = tk.Frame(right, bg=PANEL_BG)
            f.pack(fill=tk.X, padx=px, pady=1)
            tk.Label(f, text=f"{TX_LABELS[i]}:", bg=PANEL_BG, fg=TEXT,
                     font=("Consolas", 11), width=6, anchor=tk.W).pack(side=tk.LEFT)
            lbl = tk.Label(f, text="---  dBm", bg="#0d0d0d", fg=GREEN,
                           font=("Consolas", 14, "bold"), width=11,
                           anchor=tk.CENTER, relief=tk.SUNKEN, bd=1)
            lbl.pack(side=tk.LEFT, padx=4)
            self.lbl_rssi.append(lbl)

        self._sep(right)

        # ── Recording ──
        self._section(right, "🎯  THU DỮ LIỆU")

        pf = tk.Frame(right, bg=PANEL_BG)
        pf.pack(fill=tk.X, padx=px, pady=2)
        tk.Label(pf, text="Điểm:", bg=PANEL_BG, fg=TEXT,
                 font=("Segoe UI", 10)).pack(side=tk.LEFT)
        self.lbl_sel = tk.Label(pf, text="—", bg=PANEL_BG, fg=YELLOW,
                                font=("Segoe UI", 10, "bold"))
        self.lbl_sel.pack(side=tk.LEFT, padx=4)

        nf = tk.Frame(right, bg=PANEL_BG)
        nf.pack(fill=tk.X, padx=px, pady=2)
        tk.Label(nf, text="Số mẫu n:", bg=PANEL_BG, fg=TEXT,
                 font=("Segoe UI", 10)).pack(side=tk.LEFT)
        self.entry_n = tk.Entry(nf, width=7, font=("Consolas", 12),
                                bg="#111", fg="white", insertbackground="white",
                                relief=tk.FLAT, bd=2)
        self.entry_n.insert(0, "20")
        self.entry_n.pack(side=tk.LEFT, padx=4)

        bf = tk.Frame(right, bg=PANEL_BG)
        bf.pack(fill=tk.X, padx=px, pady=6)

        self.btn_rec = tk.Button(bf, text="⏺  Record", command=self._start_rec,
                                 bg="#e63946", fg="white", relief=tk.FLAT,
                                 font=("Segoe UI", 12, "bold"), width=11)
        self.btn_rec.pack(side=tk.LEFT, expand=True)

        self.btn_stop = tk.Button(bf, text="⏹ Stop", command=self._stop_rec,
                                  bg="#555", fg="white", relief=tk.FLAT,
                                  font=("Segoe UI", 12, "bold"), width=7,
                                  state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=(4, 0))

        self.lbl_prog = tk.Label(right, text="", bg=PANEL_BG, fg=TEXT,
                                 font=("Segoe UI", 10))
        self.lbl_prog.pack(padx=px, anchor=tk.W)

        self._sep(right)

        # ── Thông tin điểm ──
        self._section(right, "📊  THÔNG TIN ĐIỂM")

        self.lbl_pt_coord = tk.Label(right, text="Chưa chọn điểm", bg=PANEL_BG,
                                     fg=TEXT, font=("Segoe UI", 10))
        self.lbl_pt_coord.pack(padx=px, anchor=tk.W, pady=(0, 2))

        self.lbl_pt_samples = tk.Label(right, text="", bg=PANEL_BG,
                                       fg=TEXT, font=("Segoe UI", 10))
        self.lbl_pt_samples.pack(padx=px, anchor=tk.W)

        self.lbl_pt_status = tk.Label(right, text="", bg=PANEL_BG,
                                      fg="#888", font=("Segoe UI", 9))
        self.lbl_pt_status.pack(padx=px, anchor=tk.W, pady=(0, 2))

        self._sep(right)

        # ── Export ──
        self._section(right, "💾  XUẤT DỮ LIỆU")

        self.lbl_total = tk.Label(right, text="Mẫu phiên: 0", bg=PANEL_BG,
                                  fg=TEXT, font=("Segoe UI", 10))
        self.lbl_total.pack(padx=px, anchor=tk.W, pady=2)

        self.btn_export = tk.Button(right, text="📁  Xuất data.csv",
                                    command=self._export, bg="#457b9d",
                                    fg="white", relief=tk.FLAT,
                                    font=("Segoe UI", 12, "bold"), width=18)
        self.btn_export.pack(padx=px, pady=6)

        self.lbl_exp = tk.Label(right, text="", bg=PANEL_BG, fg=GREEN,
                                font=("Segoe UI", 9), wraplength=280,
                                justify=tk.LEFT)
        self.lbl_exp.pack(padx=px, anchor=tk.W)

        # ── Clear ──
        self.btn_clear = tk.Button(right, text="🗑  Xóa phiên", command=self._clear,
                                   bg="#333", fg="#ccc", relief=tk.FLAT,
                                   font=("Segoe UI", 10), width=18)
        self.btn_clear.pack(padx=px, pady=(4, 10))

    # helpers
    def _section(self, parent, title):
        tk.Label(parent, text=title, bg=PANEL_BG, fg=ACCENT,
                 font=("Segoe UI", 11, "bold")).pack(padx=14, pady=(12, 4), anchor=tk.W)

    def _sep(self, parent):
        ttk.Separator(parent, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8, padx=14)

    # ───────────────────── MAP DRAW ─────────────────────
    def _px(self, i):
        """Grid col → canvas x."""
        return MARGIN + i * CELL_SIZE

    def _py(self, j):
        """Grid row → canvas y."""
        return MARGIN + j * CELL_SIZE

    def _draw_map(self):
        M, CS = MARGIN, CELL_SIZE

        # 1. Cell backgrounds
        for (c, r) in self.map_cells:
            x1, y1 = self._px(c), self._py(r)
            x2, y2 = self._px(c + 1), self._py(r + 1)
            self.canvas.create_rectangle(x1, y1, x2, y2,
                                         fill=CELL_NORMAL, outline=GRID_COLOR, width=1)

        # 2. Axis tick labels (every 5 grid lines ≈ 3.0 m)
        for i in range(0, ORIGIN_COL + 1, 5):
            xm, _ = grid_to_meters(i, 0)
            self.canvas.create_text(self._px(i), M - 12,
                                    text=f"{xm:.1f}", fill="#555",
                                    font=("Consolas", 7))
        # always show origin column
        self.canvas.create_text(self._px(ORIGIN_COL), M - 12,
                                text="0.0", fill=ACCENT, font=("Consolas", 7, "bold"))

        max_j = max(j for _, j in self.map_points)
        for j in range(0, max_j + 1, 5):
            _, ym = grid_to_meters(0, j)
            self.canvas.create_text(M - 14, self._py(j),
                                    text=f"{ym:.1f}", fill="#555",
                                    font=("Consolas", 7))

        self.canvas.create_text(M - 14, self._py(0),
                                text="0.0", fill=ACCENT, font=("Consolas", 7, "bold"))

        # 3. Axis labels
        mid_i = ORIGIN_COL // 2
        self.canvas.create_text(self._px(mid_i), M - 24,
                                text="x (m) →", fill="#666", font=("Segoe UI", 8))
        self.canvas.create_text(M - 22, self._py(max_j // 2),
                                text="y\n(m)\n↓", fill="#666", font=("Segoe UI", 8))

        # 4. Origin marker
        ox, oy = self._px(ORIGIN_COL), self._py(0)
        self.canvas.create_text(ox + 14, oy + 12,
                                text="O", fill=ACCENT,
                                font=("Consolas", 9, "bold"))

        # 5. Intersection points (dùng _point_color để hiện cache)
        for (i, j) in self.map_points:
            px, py = self._px(i), self._py(j)
            r = self._point_radius(i, j)
            color = self._point_color(i, j)
            pid = self.canvas.create_oval(px - r, py - r, px + r, py + r,
                                          fill=color, outline="", width=0)
            self.point_ids[(i, j)] = pid

    def _point_color(self, i, j):
        pt = (i, j)
        if pt == self.selected_point:
            return PT_ACTIVE if self.recording else PT_SELECT
        if pt in self.points_with_data:
            return PT_DATA
        return PT_NORMAL

    def _point_radius(self, i, j):
        pt = (i, j)
        if pt == self.selected_point:
            return POINT_RADIUS + 3
        if pt in self.points_with_data:
            return POINT_RADIUS + 1
        return POINT_RADIUS

    def _refresh_point(self, i, j):
        if (i, j) in self.point_ids:
            pid = self.point_ids[(i, j)]
            px, py = self._px(i), self._py(j)
            r = self._point_radius(i, j)
            self.canvas.coords(pid, px - r, py - r, px + r, py + r)
            self.canvas.itemconfig(pid, fill=self._point_color(i, j))

    # ───────────────────── CLICK / HOVER ─────────────────────
    def _click(self, e):
        if self.recording:
            return
        i = round((e.x - MARGIN) / CELL_SIZE)
        j = round((e.y - MARGIN) / CELL_SIZE)
        if (i, j) not in self.map_points:
            return
        px, py = self._px(i), self._py(j)
        if math.hypot(e.x - px, e.y - py) > CELL_SIZE * 0.45:
            return

        prev = self.selected_point
        self.selected_point = (i, j)
        if prev:
            self._refresh_point(*prev)
        self._refresh_point(i, j)

        xm, ym = grid_to_meters(i, j)
        self.lbl_sel.config(text=f"({xm:.2f}, {ym:.2f}) m")
        self._update_point_info(i, j)

    def _hover(self, e):
        i = round((e.x - MARGIN) / CELL_SIZE)
        j = round((e.y - MARGIN) / CELL_SIZE)
        pt = (i, j) if (i, j) in self.map_points else None

        # distance check
        if pt:
            px, py = self._px(i), self._py(j)
            if math.hypot(e.x - px, e.y - py) > CELL_SIZE * 0.45:
                pt = None

        if pt == self.hovered_point:
            return

        # restore previous hover
        if self.hovered_point and self.hovered_point != self.selected_point:
            self._refresh_point(*self.hovered_point)

        self.hovered_point = pt

        if pt and pt != self.selected_point:
            pid = self.point_ids[pt]
            r = POINT_RADIUS + 2
            px, py = self._px(pt[0]), self._py(pt[1])
            self.canvas.coords(pid, px - r, py - r, px + r, py + r)
            self.canvas.itemconfig(pid, fill=PT_HOVER)

        # update hover label
        if pt:
            xm, ym = grid_to_meters(*pt)
            self.lbl_hover.config(
                text=f"Tọa độ: ({xm:.2f}, {ym:.2f}) m   |   Grid [{pt[0]}, {pt[1]}]",
                fg="#999")
        else:
            self.lbl_hover.config(
                text="Di chuột lên điểm để xem tọa độ  •  Gốc (0, 0) = góc phải trên  •  Đơn vị: mét",
                fg="#666")

    # ───────────────────── SERIAL ─────────────────────
    def _refresh_ports(self):
        ports = [p.device for p in serial.tools.list_ports.comports()]
        self.com_cb['values'] = ports
        if ports:
            self.com_cb.current(0)

    def _toggle_conn(self):
        if self.ser and self.ser.is_open:
            self._disconnect()
        else:
            self._connect()

    def _connect(self):
        port = self.com_var.get()
        if not port:
            messagebox.showwarning("Lỗi", "Chưa chọn COM port!")
            return
        try:
            self.ser = serial.Serial(port, 115200, timeout=0.1)
            self.serial_running = True
            self.serial_thread = threading.Thread(target=self._reader, daemon=True)
            self.serial_thread.start()
            self.btn_conn.config(text="Ngắt", bg="#e63946")
            self.lbl_conn.config(text=f"● Đã kết nối {port}", fg=GREEN)
        except Exception as ex:
            messagebox.showerror("Lỗi", str(ex))

    def _disconnect(self):
        self.serial_running = False
        if self.serial_thread:
            self.serial_thread.join(timeout=2)
        if self.ser:
            self.ser.close()
            self.ser = None
        self.btn_conn.config(text="Kết nối", bg="#2d6a4f")
        self.lbl_conn.config(text="● Chưa kết nối", fg=RED)

    def _reader(self):
        """Background thread – đọc serial, parse RSSI."""
        buf = ""
        while self.serial_running:
            try:
                if self.ser and self.ser.in_waiting:
                    raw = self.ser.read(self.ser.in_waiting)
                    buf += raw.decode("utf-8", errors="replace")
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        self._parse(line)
                else:
                    time.sleep(0.005)
            except Exception:
                time.sleep(0.05)

    def _parse(self, line: str):
        """Parse 1 dòng serial từ bảng ESP32, cập nhật live_rssi[].

        Format dòng active:
          ║ BLE-TX-01    ║  -45    ║    ✔      ║
        Format dòng inactive:
          ║ BLE-TX-02    ║   ---    ║    ✘      ║
        Kết thúc bảng:
          ╚══...══╝
        """
        # --- Dòng dữ liệu TX ---
        if "║" in line:
            for i, name in enumerate(TX_FULL_NAMES):
                if name in line:
                    parts = line.split("║")
                    if len(parts) >= 3:
                        raw_col = parts[2].strip()   # cột Raw RSSI
                        m = re.search(r"(-\d+)", raw_col)
                        if m:
                            with self.lock:
                                self.live_rssi[i] = int(m.group(1))
                        else:
                            with self.lock:
                                self.live_rssi[i] = None
                    break

        # --- Kết thúc bảng (╚) → 1 reading hoàn chỉnh, queue snapshot ---
        if "\u255A" in line:
            with self.lock:
                self.rssi_queue.append(list(self.live_rssi))

    # ───────────────────── RECORDING ─────────────────────
    def _start_rec(self):
        if not self.selected_point:
            messagebox.showwarning("Lưu ý", "Hãy chọn 1 điểm trên bản đồ!")
            return
        if not self.ser or not self.ser.is_open:
            messagebox.showwarning("Lưu ý", "Hãy kết nối Serial trước!")
            return
        try:
            n = int(self.entry_n.get())
            assert n > 0
        except (ValueError, AssertionError):
            messagebox.showwarning("Lỗi", "Số mẫu phải > 0!")
            return

        self.record_target = n
        self.record_count = 0
        self.recording = True
        self.btn_rec.config(state=tk.DISABLED, bg="#888")
        self.btn_stop.config(state=tk.NORMAL, bg="#e63946")
        self._refresh_point(*self.selected_point)

    def _stop_rec(self):
        self.recording = False
        self.btn_rec.config(state=tk.NORMAL, bg="#e63946")
        self.btn_stop.config(state=tk.DISABLED, bg="#555")
        self.lbl_prog.config(text=f"Dừng — đã thu {self.record_count}/{self.record_target}")
        if self.selected_point:
            self._refresh_point(*self.selected_point)

    def _capture_sample(self, rssi_snap=None):
        """Lấy 1 mẫu RSSI với tọa độ điểm hiện tại (mét).
        rssi_snap: list [rssi1, rssi2, rssi3, rssi4] đã snapshot, hoặc None để dùng live.
        """
        if not self.recording or not self.selected_point:
            return
        i, j = self.selected_point
        xm, ym = grid_to_meters(i, j)
        if rssi_snap is None:
            with self.lock:
                rssi_snap = list(self.live_rssi)
        self.session_data.append({
            "x": xm,
            "y": ym,
            "rssi_tx1": rssi_snap[0] if rssi_snap[0] is not None else "",
            "rssi_tx2": rssi_snap[1] if rssi_snap[1] is not None else "",
            "rssi_tx3": rssi_snap[2] if rssi_snap[2] is not None else "",
            "rssi_tx4": rssi_snap[3] if rssi_snap[3] is not None else "",
        })
        self.record_count += 1
        if self.record_count >= self.record_target:
            self.recording = False
            self.btn_rec.config(state=tk.NORMAL, bg="#e63946")
            self.btn_stop.config(state=tk.DISABLED, bg="#555")
            self.lbl_prog.config(text=f"✓ Xong! {self.record_count} mẫu", fg=GREEN)
            if self.selected_point:
                self._refresh_point(*self.selected_point)

    # ───────────────────── EXPORT ─────────────────────
    def _export(self):
        if not self.session_data:
            messagebox.showinfo("Thông báo", "Chưa có dữ liệu!")
            return

        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.csv")
        has_data = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
        fields = ["x", "y", "rssi_tx1", "rssi_tx2", "rssi_tx3", "rssi_tx4"]

        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if not has_data:
                w.writeheader()
            w.writerows(self.session_data)

        # --- Cập nhật cache: tính số mẫu mỗi điểm vừa xuất ---
        exported_counts = {}  # (i,j) → số mẫu xuất lần này
        for row in self.session_data:
            xm, ym = float(row["x"]), float(row["y"])
            # Chuyển ngược mét → grid index
            i = round(ORIGIN_COL - xm / CELL_M)
            j = round(ym / CELL_M)
            pt = (i, j)
            exported_counts[pt] = exported_counts.get(pt, 0) + 1

        for pt, n in exported_counts.items():
            self.point_sample_counts[pt] = self.point_sample_counts.get(pt, 0) + n
            self.points_with_data.add(pt)
            self._refresh_point(*pt)

        self._save_cache()

        cnt = len(self.session_data)
        self.session_data.clear()
        self.lbl_total.config(text="Mẫu phiên: 0")
        self.lbl_exp.config(text=f"✓ Đã ghi {cnt} mẫu → data.csv  (tọa độ mét)")
        if self.selected_point:
            self._update_point_info(*self.selected_point)

    def _clear(self):
        if self.recording:
            messagebox.showwarning("Lưu ý", "Dừng record trước khi xóa!")
            return
        self.session_data.clear()
        self.lbl_total.config(text="Mẫu phiên: 0")
        self.lbl_prog.config(text="Đã xóa dữ liệu phiên.")

    # ───────────────────── PERIODIC GUI UPDATE ─────────────────────
    def _tick(self):
        """Chạy mỗi 50 ms từ main thread — cập nhật GUI an toàn."""
        with self.lock:
            snap = list(self.live_rssi)
            queued = list(self.rssi_queue)
            self.rssi_queue.clear()

        for i in range(NUM_TX):
            if snap[i] is not None:
                self.lbl_rssi[i].config(text=f"{snap[i]}  dBm", fg=GREEN)
            else:
                self.lbl_rssi[i].config(text="---  dBm", fg=RED)

        # Xử lý tất cả RSSI snapshots trong queue
        if self.recording and queued:
            for rssi_snap in queued:
                if self.record_count >= self.record_target:
                    break
                self._capture_sample(rssi_snap)

        if self.recording:
            self.lbl_prog.config(
                text=f"⏺ Thu... {self.record_count}/{self.record_target}",
                fg=RED)

        self.lbl_total.config(text=f"Mẫu phiên: {len(self.session_data)}")

        self.root.after(50, self._tick)

    # ───────────────────── CLOSE ─────────────────────
    # ───────────────────── CACHE ─────────────────────
    def _load_cache(self):
        """Load cache từ file, khôi phục points_with_data và point_sample_counts."""
        cache = load_cache()
        counts = cache.get("point_counts", {})
        for key_str, count in counts.items():
            try:
                parts = key_str.split(",")
                pt = (int(parts[0]), int(parts[1]))
                if pt in self.map_points:
                    self.point_sample_counts[pt] = count
                    self.points_with_data.add(pt)
            except (ValueError, IndexError):
                continue

    def _save_cache(self):
        """Lưu cache ra file JSON."""
        counts = {}
        for pt, cnt in self.point_sample_counts.items():
            counts[f"{pt[0]},{pt[1]}"] = cnt
        save_cache({"point_counts": counts})

    def _update_point_info(self, i, j):
        """Cập nhật panel thông tin cho điểm (i, j)."""
        xm, ym = grid_to_meters(i, j)
        self.lbl_pt_coord.config(
            text=f"Tọa độ: ({xm:.2f}, {ym:.2f}) m  [grid {i},{j}]")

        count = self.point_sample_counts.get((i, j), 0)
        if count > 0:
            self.lbl_pt_samples.config(
                text=f"Đã thu: {count} mẫu", fg=GREEN)
            self.lbl_pt_status.config(
                text="✔ Điểm này đã có dữ liệu", fg=GREEN)
        else:
            self.lbl_pt_samples.config(
                text="Đã thu: 0 mẫu", fg=YELLOW)
            self.lbl_pt_status.config(
                text="✘ Chưa có dữ liệu tại điểm này", fg="#888")

    # ───────────────────── CLOSE ─────────────────────
    def on_close(self):
        self._save_cache()
        self.serial_running = False
        if self.ser and self.ser.is_open:
            self.ser.close()
        self.root.destroy()


# ═══════════════════════════════════════════════════════════
if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
