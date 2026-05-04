"""
utils.py — Hàm tiện ích dùng chung cho hệ thống kMkNN
======================================================
Bao gồm:
  - Đọc file cấu hình settings.yaml
  - Tính khoảng cách Euclid
  - Hàm load/save model với pickle
  - Các tiện ích logging
"""

import os
import yaml
import pickle
import json
import numpy as np
from pathlib import Path


# ═══════════════════════════════════════════════════════════
#  ĐƯỜNG DẪN GỐC
# ═══════════════════════════════════════════════════════════

# Thư mục gốc dự án (parent của src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_project_path(*parts: str) -> Path:
    """Trả về đường dẫn tuyệt đối từ project root.

    Ví dụ:
        get_project_path("data", "raw", "data.csv")
        → <project_root>/data/raw/data.csv
    """
    return PROJECT_ROOT.joinpath(*parts)


# ═══════════════════════════════════════════════════════════
#  ĐỌC CẤU HÌNH
# ═══════════════════════════════════════════════════════════

_config_cache = None


def load_config(config_path: str = None) -> dict:
    """Đọc file settings.yaml, trả về dict.

    Mặc định đọc từ config/settings.yaml trong project root.
    Kết quả được cache sau lần đọc đầu tiên.
    """
    global _config_cache
    if _config_cache is not None:
        return _config_cache

    if config_path is None:
        config_path = get_project_path("config", "settings.yaml")

    with open(config_path, "r", encoding="utf-8") as f:
        _config_cache = yaml.safe_load(f)

    return _config_cache


def reload_config(config_path: str = None) -> dict:
    """Force reload cấu hình (bỏ cache)."""
    global _config_cache
    _config_cache = None
    return load_config(config_path)


# ═══════════════════════════════════════════════════════════
#  TÍNH KHOẢNG CÁCH
# ═══════════════════════════════════════════════════════════

def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Khoảng cách Euclid giữa 2 vector.

    Args:
        a: Vector đầu vào (numpy array)
        b: Vector đầu vào (numpy array)

    Returns:
        float: Khoảng cách Euclid ||a - b||
    """
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def manhattan_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Khoảng cách Manhattan giữa 2 vector."""
    return float(np.sum(np.abs(np.asarray(a) - np.asarray(b))))


def compute_distance(a: np.ndarray, b: np.ndarray, metric: str = "euclidean") -> float:
    """Tính khoảng cách theo metric được chỉ định trong config.

    Args:
        a, b  : 2 vector
        metric: "euclidean" hoặc "manhattan"

    Returns:
        float: khoảng cách
    """
    if metric == "manhattan":
        return manhattan_distance(a, b)
    return euclidean_distance(a, b)


# ═══════════════════════════════════════════════════════════
#  LƯU / TẢI MÔ HÌNH
# ═══════════════════════════════════════════════════════════

def save_model(obj, filepath: str) -> None:
    """Lưu object Python ra file pickle.

    Args:
        obj      : Object cần lưu (scaler, kmeans model, ...)
        filepath : Đường dẫn file .pkl
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, "wb") as f:
        pickle.dump(obj, f)
    print(f"[✓] Đã lưu mô hình → {filepath}")


def load_model(filepath: str):
    """Tải object Python từ file pickle.

    Args:
        filepath: Đường dẫn file .pkl

    Returns:
        Object đã lưu trước đó

    Raises:
        FileNotFoundError: nếu file không tồn tại
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Không tìm thấy file model: {filepath}")

    with open(filepath, "rb") as f:
        obj = pickle.load(f)
    print(f"[✓] Đã tải mô hình ← {filepath}")
    return obj


def save_json(data: dict, filepath: str) -> None:
    """Lưu dict ra file JSON (cho zoned_map)."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=_json_default)
    print(f"[✓] Đã lưu JSON → {filepath}")


def load_json(filepath: str) -> dict:
    """Tải dict từ file JSON."""
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Không tìm thấy file JSON: {filepath}")

    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(obj):
    """Hỗ trợ serialize numpy types sang JSON."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
