# 🛰️ ESP32 kMkNN Indoor Positioning System

> Hệ thống định vị trong nhà sử dụng **BLE RSSI** kết hợp thuật toán **K-Means Modified KNN (kMkNN)** trên ESP32-S3.

---

## 📁 Cấu trúc dự án

```
ESP32_kMkNN_Indoor_Positioning/
│
├── data/                           # Toàn bộ dữ liệu
│   ├── raw/                        # File data.csv gốc thu từ ESP32
│   └── processed/                  # Bản đồ đã chia cụm và sắp xếp
│
├── hardware/                       # Code C/C++ nạp cho ESP32
│   ├── beacon_tx/                  # Code phát tín hiệu cho 4 ESP32 ở 4 góc
│   │   ├── main.cpp                # Source code TX
│   │   └── platformio.ini          # Cấu hình PlatformIO
│   └── scanner_rx/                 # Code thu RSSI và gửi lên Server
│       ├── main.cpp                # Source code RX
│       └── platformio.ini          # Cấu hình PlatformIO
│
├── config/                         # Cấu hình hệ thống
│   └── settings.yaml               # K lân cận, số cụm, IP server...
│
├── src/                            # Mã nguồn Python cốt lõi
│   ├── __init__.py
│   ├── data_preprocessing.py       # Chuẩn hóa dữ liệu (Z-score/Min-Max)
│   ├── buildup_phase.py            # Phase 1: K-Means clustering (Offline)
│   ├── searching_phase.py          # Phase 2: Triangle Filter + KNN (Online)
│   └── utils.py                    # Hàm hỗ trợ (Euclid, config, I/O)
│
├── models/                         # Mô hình đã huấn luyện (Offline)
│   ├── scaler.pkl                  # Mô hình chuẩn hóa
│   ├── kmeans_model.pkl            # Mô hình K-Means (tâm cụm)
│   └── zoned_map.json              # Bản đồ đã sắp xếp khoảng cách
│
├── notebooks/                      # Nghiên cứu, EDA
│   └── experiment_kMkNN.ipynb      # Test code, thử nghiệm giá trị K
│
├── server/                         # Real-time server
│   ├── app.py                      # Flask API nhận RSSI → trả (x, y)
│   └── rssi_collector.py           # GUI tkinter thu dữ liệu training
│
├── requirements.txt                # Thư viện Python cần cài
├── .gitignore                      # Git ignore rules
└── README.md                       # Tài liệu hướng dẫn (file này)
```

---

## 🔧 Yêu cầu

### Hardware
- **5× ESP32-S3 DevKitC-1 N16R8**
  - 4 board **TX** (Beacon phát BLE)
  - 1 board **RX** (Scanner thu RSSI)

### Software
- Python 3.10+
- PlatformIO (VS Code Extension)
- Thư viện Python: xem `requirements.txt`

---

## 🚀 Hướng dẫn sử dụng

### 1️⃣ Cài đặt

```bash
# Clone & chuyển vào thư mục dự án
cd ESP32_kMkNN_Indoor_Positioning

# Tạo virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS

# Cài thư viện
pip install -r requirements.txt
```

### 2️⃣ Nạp firmware ESP32

**Beacon TX** (lặp lại cho 4 board, đổi `DEVICE_NAME` mỗi lần):
```bash
cd hardware/beacon_tx
# Sửa DEVICE_NAME trong main.cpp: "BLE-TX-01", "BLE-TX-02", ...
pio run -t upload
```

**Scanner RX**:
```bash
cd hardware/scanner_rx
pio run -t upload
```

### 3️⃣ Thu dữ liệu training

```bash
# Chạy GUI thu dữ liệu
python server/rssi_collector.py
```

- Kết nối Serial với ESP32 RX
- Chọn điểm trên bản đồ
- Bấm **Record** để thu n mẫu RSSI
- Bấm **Xuất data.csv** → lưu vào `data/raw/data.csv`

### 4️⃣ Chạy Buildup Phase (Offline)

```bash
python -m src.data_preprocessing    # Tiền xử lý + lưu scaler
python -m src.buildup_phase         # K-Means + tạo zoned_map
```

Kết quả lưu trong `models/`:
- `scaler.pkl` — Mô hình chuẩn hóa
- `kmeans_model.pkl` — K-Means model
- `zoned_map.json` — Bản đồ phân vùng

### 5️⃣ Chạy Real-time Server (Online)

```bash
python server/app.py
```

API Endpoints:
| Endpoint | Method | Mô tả |
|---|---|---|
| `/api/position` | GET | Vị trí ước lượng hiện tại `{x, y}` |
| `/api/rssi` | GET | RSSI thô từ 4 TX |
| `/api/status` | GET | Trạng thái server |

---

## 📐 Thuật toán kMkNN

### Buildup Phase (Offline)
1. Thu thập dữ liệu RSSI tại các vị trí tham chiếu (RP)
2. Chuẩn hóa dữ liệu (Z-score hoặc Min-Max)
3. Chạy K-Means: chia RP thành K cụm
4. Trong mỗi cụm, tính khoảng cách từ tâm → mỗi RP
5. Sắp xếp RP theo khoảng cách (xa → gần) → **Zoned Map**

### Searching Phase (Online)
1. Nhận RSSI mới từ Scanner RX
2. Chuẩn hóa bằng scaler đã fit
3. Tìm cụm gần nhất (centroid)
4. Áp dụng **Bộ lọc Bất đẳng thức Tam giác** → loại RP không cần thiết
5. KNN (weighted) trên tập đã lọc → ước lượng **(x, y)**

---

## ⚙️ Cấu hình

Tất cả tham số nằm trong `config/settings.yaml`:

```yaml
kmeans:
  s_factor: 2.0           # K = sqrt(n) / s
  min_clusters: 5

knn:
  k_neighbors: 5           # Số lân cận
  distance_metric: euclidean

preprocessing:
  method: zscore            # zscore | minmax
```

---

## 📊 Kết quả thực nghiệm

Sử dụng notebook `notebooks/experiment_kMkNN.ipynb` để:
- Vẽ biểu đồ phân bố RSSI
- So sánh KNN thường vs kMkNN
- Tối ưu tham số K, s

---

## 👥 Tác giả

**MPEC Lab** — Multimedia Processing & Embedded Computing Laboratory

---

## 📄 License

MIT License
