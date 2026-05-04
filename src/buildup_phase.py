"""
buildup_phase.py — Giai doan 1: Phan cum K-Means (Offline)
================================================================
Thuat toan kMkNN — Buildup Phase:
  [1] Doc du lieu da chuan hoa (X_scaled) tu buoc tien xu ly
  [2] Tinh so cum K = sqrt(n) / s
  [3] Chay K-Means clustering CHI tren X_scaled (4 cot RSSI)
  [4] Trong moi cum, tinh khoang cach tu tam den tung RP
  [5] Sap xep RP trong moi cum theo khoang cach (xa -> gan)
  [6] Luu ket qua: kmeans_model.pkl + zoned_map.json

Cong thuc so cum:
  k_c = sqrt(n) / s
  Trong do:
    - n : tong so diem du lieu
    - s : hang so (s > 0), mac dinh s = 2.0

Tham khao:
  - Paper: "Indoor Positioning using K-Means Modified KNN"
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .utils import (
    load_config, get_project_path,
    save_model, save_json,
    euclidean_distance, compute_distance,
)


# ===================================================================
#  1. TINH SO CUM K
# ===================================================================

def calculate_num_clusters(n_samples: int, s_factor: float = None,
                           min_clusters: int = None) -> int:
    """Tinh so cum K theo cong thuc: K = sqrt(n) / s

    Args:
        n_samples    : Tong so mau du lieu
        s_factor     : He so chia (mac dinh tu config)
        min_clusters : So cum toi thieu (mac dinh tu config)

    Returns:
        int: So cum K
    """
    cfg = load_config()
    if s_factor is None:
        s_factor = cfg["kmeans"]["s_factor"]
    if min_clusters is None:
        min_clusters = cfg["kmeans"]["min_clusters"]

    k = int(np.sqrt(n_samples) / s_factor)
    k = max(k, min_clusters)

    print(f"\n{'='*50}")
    print(f"  TINH SO CUM K")
    print(f"{'='*50}")
    print(f"  > Cong thuc   : K = sqrt(n) / s")
    print(f"  > n (so mau)  : {n_samples}")
    print(f"  > s (he so)   : {s_factor}")
    print(f"  > sqrt(n)     : {np.sqrt(n_samples):.2f}")
    print(f"  > K tinh duoc : {int(np.sqrt(n_samples) / s_factor)}")
    print(f"  > K min       : {min_clusters}")
    print(f"  > K su dung   : {k}")
    print(f"{'='*50}\n")

    return k


# ===================================================================
#  2. CHAY K-MEANS CLUSTERING
# ===================================================================

def run_kmeans(X_scaled: np.ndarray, k_clusters: int = None,
               random_state: int = None):
    """Chay K-Means clustering tren du lieu RSSI da chuan hoa.

    QUAN TRONG: K-Means chi chay tren X_scaled (khong gian tin hieu RSSI),
    KHONG su dung toa do (x, y). Muc dich la phan vung khong gian tin hieu.

    Args:
        X_scaled     : Mang RSSI da chuan hoa (n, 4)
        k_clusters   : So cum (None = tu tinh)
        random_state : Seed (None = tu config)

    Returns:
        tuple: (kmeans_model, cluster_labels, centroids)
            - kmeans_model   : KMeans object da fit
            - cluster_labels : Nhan cum cho moi mau, shape (n,)
            - centroids      : Tam cac cum, shape (k, 4)
    """
    cfg = load_config()
    if random_state is None:
        random_state = cfg["kmeans"]["random_state"]

    if k_clusters is None:
        k_clusters = calculate_num_clusters(len(X_scaled))

    print(f"[K-Means] Dang chay clustering voi {k_clusters} cum...")
    print(f"  > Du lieu dau vao : shape {X_scaled.shape}")
    print(f"  > So cum (K)      : {k_clusters}")
    print(f"  > Random state    : {random_state}")
    print(f"  > n_init          : 10")

    kmeans = KMeans(
        n_clusters=k_clusters,
        random_state=random_state,
        n_init=10,
    )
    cluster_labels = kmeans.fit_predict(X_scaled)
    centroids = kmeans.cluster_centers_

    # In thong ke tung cum
    print(f"\n{'='*50}")
    print(f"  KET QUA K-MEANS CLUSTERING")
    print(f"{'='*50}")
    print(f"  {'Cum':>5} | {'So RP':>7} | {'% Tong':>7} | {'Inertia':>10}")
    print(f"  {'---':>5}-+-{'---':>7}-+-{'---':>7}-+-{'---':>10}")

    total = len(cluster_labels)
    for cid in range(k_clusters):
        count = np.sum(cluster_labels == cid)
        pct = count / total * 100
        # Tinh inertia cuc bo cho cum nay
        mask = cluster_labels == cid
        cluster_points = X_scaled[mask]
        local_inertia = np.sum(
            np.linalg.norm(cluster_points - centroids[cid], axis=1) ** 2
        )
        print(f"  {cid:>5d} | {count:>7d} | {pct:>6.1f}% | {local_inertia:>10.2f}")

    print(f"  {'---':>5}-+-{'---':>7}-+-{'---':>7}-+-{'---':>10}")
    print(f"  {'Tong':>5} | {total:>7d} | {100.0:>6.1f}% | {kmeans.inertia_:>10.2f}")
    print(f"{'='*50}\n")

    return kmeans, cluster_labels, centroids


# ===================================================================
#  3. XAY DUNG ZONED MAP
# ===================================================================

def build_zoned_map(df: pd.DataFrame, X_scaled: np.ndarray,
                    cluster_labels: np.ndarray,
                    centroids: np.ndarray,
                    metric: str = None) -> dict:
    """Xay dung ban do phan vung (zoned map).

    Voi moi cum:
      1. Tinh khoang cach tu centroid den moi RP trong cum
      2. Sap xep RP theo khoang cach giam dan (xa -> gan)

    Args:
        df             : DataFrame goc (chua x, y, rssi_*)
        X_scaled       : Du lieu da chuan hoa
        cluster_labels : Nhan cum cho moi mau
        centroids      : Tam cum (k, 4)
        metric         : Metric khoang cach

    Returns:
        dict: zoned_map voi key = cluster_id, value = {centroid, data_points}
    """
    if metric is None:
        cfg = load_config()
        metric = cfg["knn"]["distance_metric"]

    k_clusters = len(centroids)
    zoned_map = {}

    for cluster_id in range(k_clusters):
        mask = cluster_labels == cluster_id
        cluster_indices = df.index[mask].tolist()
        cluster_points_scaled = X_scaled[mask]
        centroid = centroids[cluster_id]

        # Tinh khoang cach den tam cum
        distances = [
            compute_distance(point, centroid, metric)
            for point in cluster_points_scaled
        ]

        # Tao danh sach RP trong cum, kem khoang cach
        data_points = []
        for idx, (orig_idx, dist) in enumerate(zip(cluster_indices, distances)):
            row = df.iloc[orig_idx]
            data_points.append({
                "original_index": int(orig_idx),
                "x": float(row["x"]),
                "y": float(row["y"]),
                "rssi_scaled": cluster_points_scaled[idx].tolist(),
                "dist_to_centroid": round(dist, 6),
            })

        # Sap xep theo khoang cach giam dan (xa -> gan)
        data_points.sort(key=lambda p: p["dist_to_centroid"], reverse=True)

        zoned_map[cluster_id] = {
            "centroid_scaled": centroid.tolist(),
            "num_points": len(data_points),
            "max_distance": data_points[0]["dist_to_centroid"] if data_points else 0,
            "data_points": data_points,
        }

    return zoned_map


# ===================================================================
#  4. PIPELINE DAY DU
# ===================================================================

def buildup_pipeline(df: pd.DataFrame, X_scaled: np.ndarray,
                     save: bool = True) -> dict:
    """Chay toan bo Buildup Phase.

    Steps:
        1. Tinh K cum = sqrt(n) / s
        2. K-Means clustering (chi tren X_scaled - RSSI)
        3. Xay dung zoned map (kem toa do tu df)
        4. Luu kmeans_model.pkl + zoned_map.json

    Args:
        df       : DataFrame da lam sach (chua x, y, rssi_*)
        X_scaled : Mang RSSI da chuan hoa (n, 4)
        save     : Co luu model ra file khong

    Returns:
        dict: {
            "kmeans_model"   : KMeans object,
            "cluster_labels" : nhan cum (n,),
            "centroids"      : tam cum (k, 4),
            "zoned_map"      : ban do phan vung,
            "k_clusters"     : so cum K,
        }
    """
    cfg = load_config()

    print("\n" + "#" * 60)
    print("  BUILDUP PHASE - PHAN CUM K-MEANS")
    print("#" * 60 + "\n")

    # 1-2. K-Means
    kmeans, labels, centroids = run_kmeans(X_scaled)

    # Gan nhan cum vao DataFrame
    df = df.copy()
    df["cluster_id"] = labels

    # 3. Xay dung zoned map
    print("[Zoned Map] Dang xay dung ban do phan vung...")
    zoned_map = build_zoned_map(df, X_scaled, labels, centroids)
    print(f"[Zoned Map] Hoan tat - {len(zoned_map)} zones\n")

    # In thong ke zoned map
    print(f"{'='*60}")
    print(f"  ZONED MAP SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Zone':>5} | {'So RP':>7} | {'Max Dist':>10} | {'Centroid (4D)':>40}")
    print(f"  {'---':>5}-+-{'---':>7}-+-{'---':>10}-+-{'---':>40}")
    for cid, zone in zoned_map.items():
        c_str = ", ".join(f"{v:.2f}" for v in zone["centroid_scaled"])
        print(f"  {cid:>5d} | {zone['num_points']:>7d} | "
              f"{zone['max_distance']:>10.4f} | [{c_str}]")
    print(f"{'='*60}\n")

    # 4. Luu
    if save:
        kmeans_path = get_project_path(cfg["paths"]["kmeans_model"])
        save_model(kmeans, kmeans_path)

        map_path = get_project_path(cfg["paths"]["zoned_map"])
        save_json(zoned_map, map_path)

    # Tong ket
    print(f"\n{'#'*60}")
    print(f"  [OK] BUILDUP PHASE HOAN TAT")
    print(f"{'#'*60}")
    print(f"  Tong mau       : {len(df)}")
    print(f"  So cum K       : {len(centroids)}")
    print(f"  Cong thuc K    : sqrt({len(df)}) / {cfg['kmeans']['s_factor']} = {len(centroids)}")
    print(f"  Zoned map      : {len(zoned_map)} zones")
    print(f"  KMeans inertia : {kmeans.inertia_:.2f}")
    print(f"  Da luu model   : {'Co' if save else 'Khong'}")
    print(f"{'#'*60}\n")

    return {
        "kmeans_model": kmeans,
        "cluster_labels": labels,
        "centroids": centroids,
        "zoned_map": zoned_map,
        "k_clusters": len(centroids),
        "df_with_clusters": df,
    }


# ===================================================================
#  CHAY TRUC TIEP
# ===================================================================

if __name__ == "__main__":
    from .data_preprocessing import preprocess_pipeline

    # Buoc 1: Tien xu ly
    prep_result = preprocess_pipeline()
    df_clean = prep_result["df_clean"]
    X_scaled = prep_result["X_scaled"]

    # Buoc 2: Buildup Phase (K-Means)
    buildup_result = buildup_pipeline(df_clean, X_scaled)

    # In tom tat
    zoned_map = buildup_result["zoned_map"]
    for cid, zone in zoned_map.items():
        print(f"  Zone {cid}: {zone['num_points']} RPs, "
              f"max_dist = {zone['max_distance']:.4f}")
