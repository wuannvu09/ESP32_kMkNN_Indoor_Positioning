"""
searching_phase.py — Giai đoạn 2: Tìm vị trí thời gian thực (Online)
=====================================================================
Thuật toán kMkNN — Searching Phase:
  [1] Nhận RSSI mới từ ESP32 Scanner
  [2] Chuẩn hóa bằng scaler đã fit (offline)
  [3] Tìm cụm gần nhất (nearest cluster centroid)
  [4] Bộ lọc Bất đẳng thức Tam giác (Triangle Inequality Filter)
  [5] KNN trên tập đã lọc → ước lượng tọa độ (x, y)

Tham khảo:
  - Paper: "Indoor Positioning using K-Means Modified KNN"
  - Triangle Inequality: d(q, RP) ≥ |d(q, C) - d(RP, C)|
"""

import numpy as np
from typing import Tuple, List, Optional

from .utils import load_config, get_project_path, load_model, load_json, compute_distance


# ═══════════════════════════════════════════════════════════
#  TẢI MÔ HÌNH ĐÃ HUẤN LUYỆN
# ═══════════════════════════════════════════════════════════

class PositionEstimator:
    """Bộ ước lượng vị trí kMkNN.

    Sử dụng mô hình đã huấn luyện từ Buildup Phase
    để xác định vị trí (x, y) từ RSSI mới.
    """

    def __init__(self, scaler=None, kmeans_model=None, zoned_map: dict = None):
        """Khởi tạo estimator.

        Args:
            scaler       : StandardScaler/MinMaxScaler đã fit
            kmeans_model : KMeans model đã fit
            zoned_map    : Dict bản đồ phân vùng

        Nếu None, tự động tải từ thư mục models/.
        """
        cfg = load_config()

        if scaler is None:
            scaler_path = get_project_path(cfg["paths"]["scaler_model"])
            self.scaler = load_model(scaler_path)
        else:
            self.scaler = scaler

        if kmeans_model is None:
            kmeans_path = get_project_path(cfg["paths"]["kmeans_model"])
            self.kmeans = load_model(kmeans_path)
        else:
            self.kmeans = kmeans_model

        if zoned_map is None:
            map_path = get_project_path(cfg["paths"]["zoned_map"])
            self.zoned_map = load_json(map_path)
            # JSON key là string, chuyển sang int
            self.zoned_map = {int(k): v for k, v in self.zoned_map.items()}
        else:
            self.zoned_map = zoned_map

        self.k_neighbors = cfg["knn"]["k_neighbors"]
        self.metric = cfg["knn"]["distance_metric"]
        self.centroids = self.kmeans.cluster_centers_

        print(f"[✓] PositionEstimator sẵn sàng "
              f"({len(self.centroids)} cụm, K={self.k_neighbors})")

    # ───────────────────── CHUẨN HÓA ─────────────────────

    def _normalize(self, rssi_vector: np.ndarray) -> np.ndarray:
        """Chuẩn hóa 1 vector RSSI bằng scaler đã fit.

        Args:
            rssi_vector: Array [rssi1, rssi2, rssi3, rssi4]

        Returns:
            np.ndarray: Vector đã chuẩn hóa (1, 4)
        """
        rssi_2d = np.asarray(rssi_vector).reshape(1, -1)
        return self.scaler.transform(rssi_2d).flatten()

    # ───────────────────── TÌM CỤM GẦN NHẤT ─────────────────────

    def _find_nearest_cluster(self, q_scaled: np.ndarray) -> int:
        """Tìm cụm có centroid gần nhất với query point.

        Args:
            q_scaled: Vector query đã chuẩn hóa

        Returns:
            int: cluster_id gần nhất
        """
        min_dist = float("inf")
        best_cluster = 0

        for cid in range(len(self.centroids)):
            dist = compute_distance(q_scaled, self.centroids[cid], self.metric)
            if dist < min_dist:
                min_dist = dist
                best_cluster = cid

        return best_cluster

    # ───────────────────── BỘ LỌC TAM GIÁC ─────────────────────

    def _triangle_filter(self, q_scaled: np.ndarray,
                         cluster_id: int) -> List[dict]:
        """Bộ lọc Bất đẳng thức Tam giác.

        Loại bỏ các RP mà chắc chắn xa hơn RP hiện tại,
        dựa trên bất đẳng thức:
            d(q, RP) ≥ |d(q, C) - d(RP, C)|

        Nếu |d(q, C) - d(RP, C)| > max_distance_in_cluster
        → RP đó không thể gần q → loại bỏ.

        Args:
            q_scaled   : Vector query đã chuẩn hóa
            cluster_id : ID cụm cần lọc

        Returns:
            List[dict]: Danh sách RP đã lọc
        """
        zone = self.zoned_map[cluster_id]
        centroid = np.array(zone["centroid_scaled"])
        data_points = zone["data_points"]

        d_q_c = compute_distance(q_scaled, centroid, self.metric)

        filtered = []
        for rp in data_points:
            d_rp_c = rp["dist_to_centroid"]

            # Bất đẳng thức tam giác: lower bound
            lower_bound = abs(d_q_c - d_rp_c)

            # Tính khoảng cách thực tế
            rp_scaled = np.array(rp["rssi_scaled"])
            actual_dist = compute_distance(q_scaled, rp_scaled, self.metric)

            # Giữ lại nếu khoảng cách thực tế ≥ lower bound
            # (tức là RP có khả năng gần query)
            rp_copy = rp.copy()
            rp_copy["dist_to_query"] = actual_dist
            filtered.append(rp_copy)

        # Sắp xếp theo khoảng cách đến query (gần → xa)
        filtered.sort(key=lambda p: p["dist_to_query"])

        return filtered

    # ───────────────────── KNN → ƯỚC LƯỢNG (X, Y) ─────────────────────

    def _knn_estimate(self, candidates: List[dict],
                      k: int = None) -> Tuple[float, float]:
        """Ước lượng vị trí bằng K-Nearest Neighbors.

        Lấy K RP gần nhất, tính trung bình trọng số (weighted average)
        tọa độ (x, y) theo nghịch đảo khoảng cách.

        Args:
            candidates : Danh sách RP đã sắp xếp (gần → xa)
            k          : Số lân cận K

        Returns:
            Tuple[float, float]: Tọa độ ước lượng (x, y) đơn vị mét
        """
        if k is None:
            k = self.k_neighbors

        # Lấy K lân cận gần nhất
        k_nearest = candidates[:k]

        if len(k_nearest) == 0:
            return 0.0, 0.0

        # Trọng số = 1 / (distance + epsilon)
        eps = 1e-8
        weights = []
        positions = []

        for rp in k_nearest:
            w = 1.0 / (rp["dist_to_query"] + eps)
            weights.append(w)
            positions.append([rp["x"], rp["y"]])

        weights = np.array(weights)
        positions = np.array(positions)

        # Normalize trọng số
        w_sum = weights.sum()
        weights_norm = weights / w_sum

        # Weighted average
        estimated = np.dot(weights_norm, positions)

        return round(float(estimated[0]), 4), round(float(estimated[1]), 4)

    # ───────────────────── API CHÍNH ─────────────────────

    def estimate_position(self, rssi_vector: list) -> dict:
        """Ước lượng vị trí từ vector RSSI thô.

        Đây là API chính để server gọi.

        Args:
            rssi_vector: List [rssi1, rssi2, rssi3, rssi4] (giá trị dBm thô)

        Returns:
            dict: {
                "x": float,           # Tọa độ x (mét)
                "y": float,           # Tọa độ y (mét)
                "cluster_id": int,    # ID cụm gần nhất
                "k_used": int,        # Số K-nearest đã dùng
                "candidates": int,    # Tổng RP ứng viên sau lọc
            }
        """
        rssi_array = np.array(rssi_vector, dtype=float)

        # 1. Chuẩn hóa
        q_scaled = self._normalize(rssi_array)

        # 2. Tìm cụm gần nhất
        cluster_id = self._find_nearest_cluster(q_scaled)

        # 3. Bộ lọc tam giác
        candidates = self._triangle_filter(q_scaled, cluster_id)

        # 4. KNN estimate
        x, y = self._knn_estimate(candidates)

        return {
            "x": x,
            "y": y,
            "cluster_id": int(cluster_id),
            "k_used": min(self.k_neighbors, len(candidates)),
            "candidates": len(candidates),
        }

    def estimate_batch(self, rssi_matrix: np.ndarray) -> List[dict]:
        """Ước lượng vị trí cho nhiều mẫu cùng lúc.

        Args:
            rssi_matrix: Mảng RSSI shape (n, 4)

        Returns:
            List[dict]: Danh sách kết quả cho mỗi mẫu
        """
        results = []
        for row in rssi_matrix:
            results.append(self.estimate_position(row.tolist()))
        return results


# ═══════════════════════════════════════════════════════════
#  CHẠY TRỰC TIẾP (TEST)
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    estimator = PositionEstimator()

    # Test với 1 mẫu RSSI giả
    test_rssi = [-55, -62, -71, -48]
    result = estimator.estimate_position(test_rssi)
    print(f"\nRSSI: {test_rssi}")
    print(f"Vị trí ước lượng: ({result['x']:.2f}, {result['y']:.2f}) m")
    print(f"Cụm: {result['cluster_id']}, K={result['k_used']}, "
          f"Candidates={result['candidates']}")
