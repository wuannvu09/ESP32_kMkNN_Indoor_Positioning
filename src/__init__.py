"""
ESP32 kMkNN Indoor Positioning System
======================================
Hệ thống định vị trong nhà sử dụng BLE RSSI kết hợp
thuật toán K-Means Modified KNN (kMkNN).

Modules:
    - data_preprocessing : Chuẩn hóa dữ liệu RSSI (Z-score / Min-Max)
    - buildup_phase      : Giai đoạn 1 — K-Means clustering, sắp xếp khoảng cách
    - searching_phase    : Giai đoạn 2 — Bộ lọc bất đẳng thức tam giác + KNN
    - utils              : Các hàm tiện ích (tính khoảng cách Euclid, đọc config...)
"""

__version__ = "1.0.0"
__author__ = "MPEC Lab"
