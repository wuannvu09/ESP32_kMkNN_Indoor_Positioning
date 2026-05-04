"""
data_preprocessing.py — Module tiền xử lý & chuẩn hóa dữ liệu RSSI
=====================================================================
Hỗ trợ 2 phương pháp chuẩn hóa:
  1. Z-score  (StandardScaler)  — đưa mean → 0, std → 1
  2. Min-Max  (MinMaxScaler)    — đưa giá trị về khoảng [0, 1]

Quy trình đầy đủ:
  1. Đọc data.csv gốc từ  data/raw/
  2. Lọc bỏ mẫu bất thường (NaN, RSSI ngoài phạm vi)
  3. Tách dữ liệu:
       • X  — Tín hiệu đầu vào  (4 cột RSSI)
       • y  — Tọa độ mục tiêu   (cột x, y)
  4. Chuẩn hóa X bằng scaler đã chọn
  5. Lưu scaler   → models/scaler.pkl   (dùng lại cho ESP32 real-time)
  6. Lưu dữ liệu  → data/processed/     (X_scaled.npy, y.npy, data_clean.csv)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

from .utils import load_config, get_project_path, save_model, load_model


# ═══════════════════════════════════════════════════════════
#  1. ĐỌC VÀ LÀM SẠCH DỮ LIỆU
# ═══════════════════════════════════════════════════════════

def load_raw_data(csv_path: str = None) -> pd.DataFrame:
    """Đọc file data.csv gốc.

    Args:
        csv_path: Đường dẫn tới file CSV. Nếu None, dùng từ config.

    Returns:
        DataFrame với các cột: x, y, rssi_tx1, rssi_tx2, rssi_tx3, rssi_tx4
    """
    if csv_path is None:
        cfg = load_config()
        csv_path = get_project_path(cfg["paths"]["raw_data"])

    df = pd.read_csv(csv_path)
    print(f"[✓] Đã đọc {len(df)} mẫu từ {csv_path}")
    return df


def clean_data(df: pd.DataFrame, features: list = None) -> pd.DataFrame:
    """Lọc bỏ các mẫu không hợp lệ.

    Loại bỏ:
      - Hàng có giá trị NaN trong cột RSSI
      - Hàng có RSSI ngoài phạm vi hợp lý [-100, -10] dBm

    Args:
        df       : DataFrame gốc
        features : Danh sách cột RSSI cần kiểm tra

    Returns:
        DataFrame đã làm sạch
    """
    if features is None:
        cfg = load_config()
        features = cfg["preprocessing"]["features"]

    df_clean = df.copy()

    # Chuyển sang numeric, ép lỗi thành NaN
    for col in features:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")

    # Bỏ hàng NaN
    before = len(df_clean)
    df_clean = df_clean.dropna(subset=features)

    # Lọc phạm vi RSSI hợp lý
    for col in features:
        df_clean = df_clean[(df_clean[col] >= -100) & (df_clean[col] <= -10)]

    after = len(df_clean)
    removed = before - after
    if removed > 0:
        print(f"[!] Đã loại {removed} mẫu không hợp lệ ({before} → {after})")
    else:
        print(f"[✓] Dữ liệu sạch: {after} mẫu, không có mẫu bất thường")

    return df_clean.reset_index(drop=True)


# ═══════════════════════════════════════════════════════════
#  2. TÁCH DỮ LIỆU: X (RSSI) và y (TỌA ĐỘ)
# ═══════════════════════════════════════════════════════════

def split_features_targets(
    df: pd.DataFrame,
    features: list = None,
    targets: list = None,
) -> tuple:
    """Chia DataFrame thành phần đầu vào (X) và mục tiêu (y).

    Args:
        df       : DataFrame đã làm sạch
        features : Danh sách cột đặc trưng (RSSI). Mặc định lấy từ config.
        targets  : Danh sách cột mục tiêu. Mặc định ["x", "y"].

    Returns:
        tuple: (X, y)
            X : np.ndarray shape (n_samples, 4) — 4 cột RSSI
            y : np.ndarray shape (n_samples, 2) — tọa độ (x, y)
    """
    if features is None:
        cfg = load_config()
        features = cfg["preprocessing"]["features"]

    if targets is None:
        targets = ["x", "y"]

    X = df[features].values
    y = df[targets].values

    print(f"\n{'-'*50}")
    print(f"  TACH DU LIEU THANH CONG")
    print(f"{'-'*50}")
    print(f"  > X (tin hieu dau vao)  : shape {X.shape}")
    print(f"    Cac cot: {features}")
    print(f"  > y (toa do muc tieu)    : shape {y.shape}")
    print(f"    Cac cot: {targets}")
    print(f"{'-'*50}\n")

    return X, y


# ═══════════════════════════════════════════════════════════
#  3. CHUẨN HÓA (NORMALIZATION / STANDARDIZATION)
# ═══════════════════════════════════════════════════════════

def fit_scaler(X: np.ndarray, method: str = None):
    """Fit scaler trên dữ liệu training.

    Cả K-Means và KNN đều sử dụng khoảng cách Euclidean.
    Nếu không chuẩn hóa, tính toán khoảng cách sẽ bị sai lệch
    do các đặc trưng RSSI có thang đo khác nhau.

    Hai phương pháp:
      • zscore (StandardScaler):
          X_scaled = (X - mean) / std
          → Mean = 0, Std = 1
      • minmax (MinMaxScaler):
          X_scaled = (X - X_min) / (X_max - X_min)
          → Giá trị nằm trong [0, 1]

    Args:
        X      : Mảng RSSI shape (n_samples, 4)
        method : "zscore" hoặc "minmax". Nếu None, đọc từ config.

    Returns:
        tuple: (X_scaled, scaler)
    """
    if method is None:
        cfg = load_config()
        method = cfg["preprocessing"]["method"]

    if method == "minmax":
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    # In thông tin chi tiết về scaler
    print(f"\n{'='*50}")
    print(f"  CHUAN HOA DU LIEU -- {method.upper()}")
    print(f"{'='*50}")
    print(f"  > Phuong phap : {method}")
    print(f"  > So mau      : {X.shape[0]}")
    print(f"  > So dac trung: {X.shape[1]}")

    if method == "zscore":
        print(f"\n  Thông số Z-score cho từng cột RSSI:")
        cfg = load_config()
        features = cfg["preprocessing"]["features"]
        for i, col in enumerate(features):
            print(f"    {col}: mean = {scaler.mean_[i]:.2f}, "
                  f"std = {scaler.scale_[i]:.2f}")
    elif method == "minmax":
        print(f"\n  Thông số Min-Max cho từng cột RSSI:")
        cfg = load_config()
        features = cfg["preprocessing"]["features"]
        for i, col in enumerate(features):
            print(f"    {col}: min = {scaler.data_min_[i]:.2f}, "
                  f"max = {scaler.data_max_[i]:.2f}")

    print(f"\n  Ket qua sau chuan hoa:")
    print(f"    X_scaled min  = {X_scaled.min(axis=0)}")
    print(f"    X_scaled max  = {X_scaled.max(axis=0)}")
    print(f"    X_scaled mean = {X_scaled.mean(axis=0).round(4)}")
    print(f"    X_scaled std  = {X_scaled.std(axis=0).round(4)}")
    print(f"{'='*50}\n")

    return X_scaled, scaler


def transform_data(X: np.ndarray, scaler) -> np.ndarray:
    """Chuẩn hóa dữ liệu mới bằng scaler đã fit.

    Dùng cho tín hiệu RSSI thực tế thu được từ ESP32.

    Args:
        X      : Mảng RSSI shape (n_samples, 4)
        scaler : Scaler đã fit (từ fit_scaler hoặc load_model)

    Returns:
        np.ndarray: Dữ liệu đã chuẩn hóa
    """
    return scaler.transform(X)


def load_scaler(scaler_path: str = None):
    """Tải scaler đã lưu (dùng cho ESP32 real-time).

    Args:
        scaler_path: Đường dẫn file .pkl. Nếu None, dùng từ config.

    Returns:
        Scaler object (StandardScaler hoặc MinMaxScaler)
    """
    if scaler_path is None:
        cfg = load_config()
        scaler_path = get_project_path(cfg["paths"]["scaler_model"])

    return load_model(scaler_path)


# ═══════════════════════════════════════════════════════════
#  4. LƯU DỮ LIỆU ĐÃ XỬ LÝ
# ═══════════════════════════════════════════════════════════

def save_processed_data(
    df_clean: pd.DataFrame,
    X_scaled: np.ndarray,
    y: np.ndarray,
    output_dir: str = None,
) -> None:
    """Lưu dữ liệu đã xử lý ra thư mục data/processed/.

    Tạo 3 file:
      - data_clean.csv  : DataFrame sạch (để review)
      - X_scaled.npy    : Mảng RSSI đã chuẩn hóa
      - y.npy           : Mảng tọa độ mục tiêu

    Args:
        df_clean   : DataFrame đã làm sạch
        X_scaled   : Mảng RSSI đã chuẩn hóa
        y          : Mảng tọa độ (x, y)
        output_dir : Thư mục đầu ra. Nếu None, dùng từ config.
    """
    if output_dir is None:
        cfg = load_config()
        output_dir = get_project_path(cfg["paths"]["processed_data"])

    from pathlib import Path
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Lưu DataFrame sạch
    csv_path = output_dir / "data_clean.csv"
    df_clean.to_csv(csv_path, index=False)

    # Lưu mảng numpy
    np.save(output_dir / "X_scaled.npy", X_scaled)
    np.save(output_dir / "y.npy", y)

    print(f"[OK] Da luu du lieu da xu ly vao: {output_dir}")
    print(f"    > data_clean.csv : {len(df_clean)} mau")
    print(f"    > X_scaled.npy   : shape {X_scaled.shape}")
    print(f"    > y.npy          : shape {y.shape}")


# ═══════════════════════════════════════════════════════════
#  5. PIPELINE ĐẦY ĐỦ
# ═══════════════════════════════════════════════════════════

def preprocess_pipeline(csv_path: str = None, save: bool = True):
    """Chạy toàn bộ pipeline tiền xử lý.

    Steps:
        1. Đọc data.csv
        2. Làm sạch dữ liệu
        3. Tách X (RSSI) và y (tọa độ)
        4. Chuẩn hóa X bằng scaler
        5. Lưu scaler   → models/scaler.pkl
        6. Lưu dữ liệu  → data/processed/

    Args:
        csv_path : Đường dẫn CSV (None = dùng config)
        save     : Có lưu scaler và dữ liệu ra file không

    Returns:
        dict: {
            "df_clean"  : DataFrame đã làm sạch,
            "X"         : np.ndarray — RSSI gốc (chưa chuẩn hóa),
            "X_scaled"  : np.ndarray — RSSI đã chuẩn hóa,
            "y"         : np.ndarray — tọa độ (x, y),
            "scaler"    : Scaler object,
        }
    """
    cfg = load_config()
    features = cfg["preprocessing"]["features"]

    print("\n" + "#" * 60)
    print("  PIPELINE TIEN XU LY DU LIEU RSSI")
    print("#" * 60 + "\n")

    # ── Bước 1: Đọc dữ liệu ──
    print("-- Buoc 1/5: Doc du lieu goc --")
    df = load_raw_data(csv_path)

    # ── Bước 2: Làm sạch ──
    print("\n-- Buoc 2/5: Lam sach du lieu --")
    df_clean = clean_data(df, features)

    # ── Bước 3: Tách X và y ──
    print("\n-- Buoc 3/5: Tach tin hieu RSSI (X) va toa do (y) --")
    X, y = split_features_targets(df_clean, features)

    # ── Bước 4: Chuẩn hóa ──
    print("-- Buoc 4/5: Chuan hoa du lieu RSSI --")
    X_scaled, scaler = fit_scaler(X)

    # ── Bước 5: Lưu ──
    if save:
        print("-- Buoc 5/5: Luu scaler & du lieu --")
        # Luu scaler
        scaler_path = get_project_path(cfg["paths"]["scaler_model"])
        save_model(scaler, scaler_path)
        print(f"  [!] QUAN TRONG: Scaler da duoc luu tai {scaler_path}")
        print(f"  -> Dung file nay de chuan hoa tin hieu ESP32 thuc te!\n")

        # Luu du lieu da xu ly
        save_processed_data(df_clean, X_scaled, y)

    # ── Tổng kết ──
    print(f"\n{'#'*60}")
    print(f"  [OK] TIEN XU LY HOAN TAT")
    print(f"{'#'*60}")
    print(f"  So mau goc     : {len(df)}")
    print(f"  So mau sach    : {len(df_clean)}")
    print(f"  Kich thuoc X   : {X_scaled.shape}  (RSSI da chuan hoa)")
    print(f"  Kich thuoc y   : {y.shape}  (toa do x, y)")
    print(f"  Phuong phap    : {cfg['preprocessing']['method']}")
    print(f"  Scaler da luu  : {'Co' if save else 'Khong'}")
    print(f"{'#'*60}\n")

    return {
        "df_clean": df_clean,
        "X": X,
        "X_scaled": X_scaled,
        "y": y,
        "scaler": scaler,
    }


# ═══════════════════════════════════════════════════════════
#  6. HÀM TIỆN ÍCH CHO ESP32 REAL-TIME
# ═══════════════════════════════════════════════════════════

def normalize_esp32_rssi(rssi_values: list, scaler=None) -> np.ndarray:
    """Chuẩn hóa tín hiệu RSSI thực tế từ ESP32.

    Sử dụng scaler đã fit từ dữ liệu training.
    Hàm này được gọi bởi server khi nhận RSSI từ ESP32.

    Args:
        rssi_values : List 4 giá trị RSSI [rssi1, rssi2, rssi3, rssi4]
        scaler      : Scaler đã fit. Nếu None, tải từ models/scaler.pkl

    Returns:
        np.ndarray shape (1, 4): RSSI đã chuẩn hóa

    Example:
        >>> scaler = load_scaler()
        >>> rssi_raw = [-65, -78, -82, -85]
        >>> rssi_norm = normalize_esp32_rssi(rssi_raw, scaler)
        >>> print(rssi_norm)  # [[0.23, -0.51, 0.12, -0.34]]  (nếu dùng zscore)
    """
    if scaler is None:
        scaler = load_scaler()

    X_raw = np.array(rssi_values).reshape(1, -1)
    X_norm = scaler.transform(X_raw)
    return X_norm


# ═══════════════════════════════════════════════════════════
#  CHẠY TRỰC TIẾP
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    result = preprocess_pipeline()

    df_clean = result["df_clean"]
    X = result["X"]
    X_scaled = result["X_scaled"]
    y = result["y"]
    scaler = result["scaler"]

    # In vai mau dau tien
    print("\n== DU LIEU GOC (5 mau dau) ==")
    print(df_clean.head())

    print("\n== X (RSSI goc, 3 mau dau) ==")
    print(X[:3])

    print("\n== X_scaled (RSSI da chuan hoa, 3 mau dau) ==")
    print(X_scaled[:3])

    print("\n== y (toa do, 3 mau dau) ==")
    print(y[:3])

    # Demo: chuan hoa tin hieu ESP32 moi
    print("\n== DEMO: Chuan hoa tin hieu ESP32 thuc te ==")
    rssi_test = [-65, -78, -82, -85]
    rssi_norm = normalize_esp32_rssi(rssi_test, scaler)
    print(f"  RSSI gốc    : {rssi_test}")
    print(f"  RSSI chuẩn  : {rssi_norm[0].round(4)}")
