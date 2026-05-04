"""
evaluate_model.py -- Danh gia mo hinh kMkNN Indoor Positioning
================================================================
Cac chi so danh gia:
  - MAE  (Mean Absolute Error) theo x, y va tong hop
  - RMSE (Root Mean Square Error)
  - Median Error
  - Max Error
  - Error Percentile (50th, 75th, 90th, 95th)
  - Accuracy tai nguong (% mau co sai so < threshold)

Phuong phap:
  - Train/Test split (80/20) theo vi tri (RP)
  - Leave-One-Location-Out Cross Validation
  - So sanh kMkNN vs KNN thuan (baseline)
"""

import time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler

from .utils import load_config, get_project_path
from .data_preprocessing import load_raw_data, clean_data, split_features_targets
from .buildup_phase import run_kmeans, build_zoned_map, calculate_num_clusters
from .searching_phase import PositionEstimator


# ===================================================================
#  1. TINH SAI SO
# ===================================================================

def compute_errors(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Tinh cac chi so sai so dinh vi.

    Args:
        y_true: Toa do thuc (n, 2)
        y_pred: Toa do uoc luong (n, 2)

    Returns:
        dict chua cac chi so
    """
    diff = y_true - y_pred
    euclidean_errors = np.sqrt(np.sum(diff ** 2, axis=1))

    mae_x = np.mean(np.abs(diff[:, 0]))
    mae_y = np.mean(np.abs(diff[:, 1]))
    mae_total = np.mean(euclidean_errors)
    mse_total = np.mean(euclidean_errors ** 2)
    rmse = np.sqrt(mse_total)
    median_err = np.median(euclidean_errors)
    max_err = np.max(euclidean_errors)
    std_err = np.std(euclidean_errors)

    pct = {
        "p50": np.percentile(euclidean_errors, 50),
        "p75": np.percentile(euclidean_errors, 75),
        "p90": np.percentile(euclidean_errors, 90),
        "p95": np.percentile(euclidean_errors, 95),
    }

    # Accuracy tai cac nguong (met)
    thresholds = [0.3, 0.5, 0.6, 1.0, 1.5, 2.0]
    accuracy = {}
    for t in thresholds:
        acc = np.mean(euclidean_errors <= t) * 100
        accuracy[f"<{t}m"] = round(acc, 2)

    return {
        "mae_x": round(mae_x, 4),
        "mae_y": round(mae_y, 4),
        "mae": round(mae_total, 4),
        "mse": round(mse_total, 4),
        "rmse": round(rmse, 4),
        "median": round(median_err, 4),
        "max": round(max_err, 4),
        "std": round(std_err, 4),
        "percentiles": pct,
        "accuracy": accuracy,
        "errors": euclidean_errors,
    }


def print_metrics(metrics: dict, title: str = ""):
    """In bang chi so danh gia."""
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")
    print(f"  MAE (x)      : {metrics['mae_x']:.4f} m")
    print(f"  MAE (y)      : {metrics['mae_y']:.4f} m")
    print(f"  MAE (2D)     : {metrics['mae']:.4f} m")
    print(f"  MSE          : {metrics['mse']:.4f} m^2")
    print(f"  RMSE         : {metrics['rmse']:.4f} m")
    print(f"  Median Error : {metrics['median']:.4f} m")
    print(f"  Max Error    : {metrics['max']:.4f} m")
    print(f"  Std Error    : {metrics['std']:.4f} m")
    print(f"  ---")
    print(f"  Percentiles:")
    for k, v in metrics["percentiles"].items():
        print(f"    {k}: {v:.4f} m")
    print(f"  ---")
    print(f"  Accuracy (% mau co sai so nho hon nguong):")
    for k, v in metrics["accuracy"].items():
        bar = "#" * int(v / 5)
        print(f"    {k:>5}: {v:6.2f}%  {bar}")
    print(f"{'='*55}\n")


# ===================================================================
#  2. DANH GIA kMkNN (TRAIN/TEST SPLIT)
# ===================================================================

def evaluate_kmknn_split(test_size: float = 0.2, random_state: int = 42):
    """Danh gia kMkNN bang Train/Test split.

    Quy trinh:
      1. Doc va lam sach du lieu
      2. Split train/test (theo random)
      3. Fit scaler + KMeans tren TRAIN
      4. Xay dung zoned_map tu TRAIN
      5. Chay searching phase tren TEST
      6. Tinh sai so

    Args:
        test_size    : Ti le test (0.2 = 20%)
        random_state : Seed

    Returns:
        dict: ket qua danh gia
    """
    cfg = load_config()
    features = cfg["preprocessing"]["features"]
    method = cfg["preprocessing"]["method"]

    print("\n" + "#" * 60)
    print("  DANH GIA MO HINH kMkNN (Train/Test Split)")
    print("#" * 60)

    # 1. Doc du lieu
    print("\n[1/6] Doc va lam sach du lieu...")
    df = load_raw_data()
    df = clean_data(df, features)
    X, y = split_features_targets(df, features)
    n_total = len(df)

    # 2. Split
    print(f"[2/6] Split: {int((1-test_size)*100)}% train / {int(test_size*100)}% test...")
    X_train, X_test, y_train, y_test, df_train_idx, df_test_idx = train_test_split(
        X, y, df.index, test_size=test_size, random_state=random_state
    )
    df_train = df.iloc[df_train_idx].reset_index(drop=True)
    print(f"  Train: {len(X_train)} mau | Test: {len(X_test)} mau")

    # 3. Fit scaler tren TRAIN
    print(f"[3/6] Fit scaler ({method}) tren train set...")
    if method == "minmax":
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # 4. KMeans + zoned_map tren TRAIN
    print("[4/6] Chay K-Means tren train set...")
    kmeans, labels, centroids = run_kmeans(X_train_scaled)
    df_train_copy = df_train.copy()
    df_train_copy["cluster_id"] = labels
    zoned_map = build_zoned_map(df_train_copy, X_train_scaled, labels, centroids)

    # 5. Chay searching phase tren TEST
    print("[5/6] Uoc luong vi tri tren test set...")
    estimator = PositionEstimator(
        scaler=scaler,
        kmeans_model=kmeans,
        zoned_map=zoned_map,
    )

    t_start = time.time()
    y_pred = []
    for i in range(len(X_test)):
        rssi_raw = X_test[i].tolist()
        result = estimator.estimate_position(rssi_raw)
        y_pred.append([result["x"], result["y"]])
    t_elapsed = time.time() - t_start
    y_pred = np.array(y_pred)

    # 6. Tinh sai so
    print("[6/6] Tinh chi so danh gia...")
    metrics = compute_errors(y_test, y_pred)
    metrics["time_total"] = round(t_elapsed, 3)
    metrics["time_per_sample"] = round(t_elapsed / len(X_test) * 1000, 3)
    metrics["n_train"] = len(X_train)
    metrics["n_test"] = len(X_test)

    print_metrics(metrics, "KET QUA kMkNN (Train/Test Split)")
    print(f"  Thoi gian tong: {metrics['time_total']:.3f}s")
    print(f"  Thoi gian/mau : {metrics['time_per_sample']:.3f}ms")

    return metrics


# ===================================================================
#  3. SO SANH voi KNN THUAN (BASELINE)
# ===================================================================

def evaluate_baseline_knn(test_size: float = 0.2, random_state: int = 42):
    """Danh gia KNN thuan (khong co K-Means) de so sanh.

    Args:
        test_size    : Ti le test
        random_state : Seed

    Returns:
        dict: ket qua danh gia
    """
    cfg = load_config()
    features = cfg["preprocessing"]["features"]
    method = cfg["preprocessing"]["method"]
    k = cfg["knn"]["k_neighbors"]

    print("\n" + "#" * 60)
    print("  DANH GIA BASELINE KNN (khong K-Means)")
    print("#" * 60)

    # Doc du lieu
    df = load_raw_data()
    df = clean_data(df, features)
    X, y = split_features_targets(df, features)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Fit scaler
    if method == "minmax":
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # KNN thuan (sklearn)
    print(f"  KNN voi K={k}, metric=euclidean...")
    knn = KNeighborsRegressor(n_neighbors=k, weights="distance", metric="euclidean")
    knn.fit(X_train_scaled, y_train)

    t_start = time.time()
    y_pred = knn.predict(X_test_scaled)
    t_elapsed = time.time() - t_start

    metrics = compute_errors(y_test, y_pred)
    metrics["time_total"] = round(t_elapsed, 3)
    metrics["time_per_sample"] = round(t_elapsed / len(X_test) * 1000, 3)
    metrics["n_train"] = len(X_train)
    metrics["n_test"] = len(X_test)

    print_metrics(metrics, "KET QUA BASELINE KNN (khong K-Means)")
    print(f"  Thoi gian tong: {metrics['time_total']:.3f}s")
    print(f"  Thoi gian/mau : {metrics['time_per_sample']:.3f}ms")

    return metrics


# ===================================================================
#  4. DANH GIA TREN TOAN BO DU LIEU (dung model da luu)
# ===================================================================

def evaluate_full_dataset():
    """Danh gia tren toan bo du lieu bang model da luu.

    Dung scaler, kmeans, zoned_map tu thu muc models/.
    """
    cfg = load_config()
    features = cfg["preprocessing"]["features"]

    print("\n" + "#" * 60)
    print("  DANH GIA TREN TOAN BO DU LIEU (model da luu)")
    print("#" * 60)

    # Doc du lieu
    df = load_raw_data()
    df = clean_data(df, features)
    X, y = split_features_targets(df, features)

    # Tai model da luu
    estimator = PositionEstimator()

    # Uoc luong
    print(f"  Dang uoc luong {len(X)} mau...")
    t_start = time.time()
    y_pred = []
    for i in range(len(X)):
        result = estimator.estimate_position(X[i].tolist())
        y_pred.append([result["x"], result["y"]])
    t_elapsed = time.time() - t_start
    y_pred = np.array(y_pred)

    metrics = compute_errors(y, y_pred)
    metrics["time_total"] = round(t_elapsed, 3)
    metrics["time_per_sample"] = round(t_elapsed / len(X) * 1000, 3)

    print_metrics(metrics, "KET QUA TREN TOAN BO DU LIEU (Training Error)")
    print(f"  Thoi gian tong: {metrics['time_total']:.3f}s")
    print(f"  Thoi gian/mau : {metrics['time_per_sample']:.3f}ms")

    return metrics


# ===================================================================
#  5. SO SANH TONG HOP
# ===================================================================

def compare_models(test_size: float = 0.2, random_state: int = 42):
    """So sanh kMkNN vs KNN thuan.

    Returns:
        dict voi 2 key: "kmknn" va "baseline_knn"
    """
    print("\n" + "=" * 60)
    print("       SO SANH MO HINH: kMkNN vs KNN THUAN")
    print("=" * 60)

    # Chay danh gia
    kmknn = evaluate_kmknn_split(test_size, random_state)
    knn = evaluate_baseline_knn(test_size, random_state)

    # Bang so sanh
    print("\n" + "=" * 60)
    print("  BANG SO SANH TONG HOP")
    print("=" * 60)
    print(f"  {'Chi so':<20} | {'kMkNN':>10} | {'KNN thuan':>10} | {'Chenh lech':>10}")
    print(f"  {'-'*20}-+-{'-'*10}-+-{'-'*10}-+-{'-'*10}")

    rows = [
        ("MAE (m)", kmknn["mae"], knn["mae"]),
        ("RMSE (m)", kmknn["rmse"], knn["rmse"]),
        ("Median (m)", kmknn["median"], knn["median"]),
        ("Max (m)", kmknn["max"], knn["max"]),
        ("Std (m)", kmknn["std"], knn["std"]),
        ("Time/sample (ms)", kmknn["time_per_sample"], knn["time_per_sample"]),
    ]

    for name, v1, v2 in rows:
        diff = v1 - v2
        sign = "+" if diff > 0 else ""
        print(f"  {name:<20} | {v1:>10.4f} | {v2:>10.4f} | {sign}{diff:>9.4f}")

    # Accuracy comparison
    print(f"\n  {'Accuracy':<20} | {'kMkNN':>10} | {'KNN thuan':>10}")
    print(f"  {'-'*20}-+-{'-'*10}-+-{'-'*10}")
    for key in kmknn["accuracy"]:
        v1 = kmknn["accuracy"][key]
        v2 = knn["accuracy"][key]
        print(f"  {key:<20} | {v1:>9.2f}% | {v2:>9.2f}%")

    print(f"\n{'='*60}\n")

    return {"kmknn": kmknn, "baseline_knn": knn}


# ===================================================================
#  6. DANH GIA THEO VI TRI (Error per Location)
# ===================================================================

def evaluate_per_location():
    """Danh gia sai so trung binh tai moi vi tri RP.

    Returns:
        DataFrame voi cot: x, y, mae, rmse, n_samples
    """
    cfg = load_config()
    features = cfg["preprocessing"]["features"]

    print("\n[Per-Location] Dang danh gia...")
    df = load_raw_data()
    df = clean_data(df, features)
    X, y = split_features_targets(df, features)

    estimator = PositionEstimator()

    # Uoc luong toan bo
    y_pred = []
    for i in range(len(X)):
        result = estimator.estimate_position(X[i].tolist())
        y_pred.append([result["x"], result["y"]])
    y_pred = np.array(y_pred)

    # Group theo vi tri
    df_result = pd.DataFrame({
        "x_true": y[:, 0], "y_true": y[:, 1],
        "x_pred": y_pred[:, 0], "y_pred": y_pred[:, 1],
    })
    df_result["error"] = np.sqrt(
        (df_result["x_true"] - df_result["x_pred"])**2 +
        (df_result["y_true"] - df_result["y_pred"])**2
    )
    df_result["location"] = df_result.apply(
        lambda r: f"({r['x_true']:.1f}, {r['y_true']:.1f})", axis=1
    )

    grouped = df_result.groupby("location").agg(
        x=("x_true", "first"),
        y=("y_true", "first"),
        mae=("error", "mean"),
        rmse=("error", lambda e: np.sqrt(np.mean(e**2))),
        max_err=("error", "max"),
        n_samples=("error", "count"),
    ).reset_index().sort_values("mae", ascending=False)

    print(f"\n{'='*70}")
    print(f"  SAI SO THEO VI TRI (sap xep giam dan)")
    print(f"{'='*70}")
    print(f"  {'Vi tri':<15} | {'MAE':>8} | {'RMSE':>8} | {'Max':>8} | {'N':>5}")
    print(f"  {'-'*15}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*5}")
    for _, row in grouped.iterrows():
        print(f"  {row['location']:<15} | {row['mae']:>7.4f}m | "
              f"{row['rmse']:>7.4f}m | {row['max_err']:>7.4f}m | {int(row['n_samples']):>5}")
    print(f"{'='*70}\n")

    return grouped


# ===================================================================
#  7. DANH GIA CROSS-VALIDATION & TUNING K
# ===================================================================

def evaluate_cross_validation(k_values=[3, 5, 7], n_splits=5, test_size=0.2, random_state=42):
    """5-Fold Cross Validation de tim K toi uu va tinh MSE.

    1. Chia du lieu thanh 80% (CV) va 20% (Test).
    2. Tren 80% du lieu, thuc hien 5-Fold CV:
       - Voi moi fold: chia train_fold, val_fold.
       - Voi moi gia tri k:
         + Train kMkNN tren train_fold
         + Tinh MSE tren val_fold
    3. Tinh MSE trung binh cho moi k. Chon k co MSE thap nhat.
    4. Train lai tren toan bo 80% voi k toi uu.
    5. Test tren 20% giu lai va bao cao MSE, lap bang so sanh.
    """
    cfg = load_config()
    features = cfg["preprocessing"]["features"]
    method = cfg["preprocessing"]["method"]

    print("\n" + "=" * 70)
    print(f"  DANH GIA CHEO (CROSS-VALIDATION) {n_splits}-FOLD CHO K = {k_values}")
    print("=" * 70)

    # 1. Doc du lieu
    df = load_raw_data()
    df = clean_data(df, features)
    X, y = split_features_targets(df, features)

    # 2. Hold-out Test set (20%)
    X_cv, X_test, y_cv, y_test, df_cv_idx, df_test_idx = train_test_split(
        X, y, df.index, test_size=test_size, random_state=random_state
    )
    df_cv = df.iloc[df_cv_idx].reset_index(drop=True)

    print(f"[1] Chia du lieu: {len(X_cv)} mau cho CV (Train+Val), {len(X_test)} mau cho Final Test.")

    # 3. 5-Fold Cross Validation
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    k_mse_scores = {k: [] for k in k_values}

    print(f"\n[2] Bat dau {n_splits}-Fold CV...")
    fold = 1
    for train_idx, val_idx in kf.split(X_cv):
        print(f"\n  -> Fold {fold}/{n_splits}:")
        X_train_fold, X_val_fold = X_cv[train_idx], X_cv[val_idx]
        y_train_fold, y_val_fold = y_cv[train_idx], y_cv[val_idx]
        df_train_fold = df_cv.iloc[train_idx].reset_index(drop=True)

        # Chuan hoa
        if method == "minmax":
            scaler = MinMaxScaler()
        else:
            scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_fold)

        # Buildup Phase
        kmeans, labels, centroids = run_kmeans(X_train_scaled)
        df_train_fold_copy = df_train_fold.copy()
        df_train_fold_copy["cluster_id"] = labels
        zoned_map = build_zoned_map(df_train_fold_copy, X_train_scaled, labels, centroids)

        # Searching Phase tren Val fold cho cac gia tri k
        for k in k_values:
            estimator = PositionEstimator(scaler=scaler, kmeans_model=kmeans, zoned_map=zoned_map)
            estimator.k_neighbors = k # Override k
            
            y_pred_val = []
            for i in range(len(X_val_fold)):
                res = estimator.estimate_position(X_val_fold[i].tolist())
                y_pred_val.append([res["x"], res["y"]])
            y_pred_val = np.array(y_pred_val)
            
            val_metrics = compute_errors(y_val_fold, y_pred_val)
            k_mse_scores[k].append(val_metrics["mse"])
            print(f"     [K={k}] Validation MSE = {val_metrics['mse']:.4f} m^2")
        
        fold += 1

    # Tinh trung binh MSE cho moi K
    avg_k_mse = {k: np.mean(scores) for k, scores in k_mse_scores.items()}
    best_k = min(avg_k_mse, key=avg_k_mse.get)

    print("\n[3] Ket qua Cross-Validation (Average MSE):")
    for k in k_values:
        mark = " (* TOI UU *)" if k == best_k else ""
        print(f"  -> K = {k}: MSE = {avg_k_mse[k]:.4f} m^2{mark}")

    # 4. Train tren toan bo 80% CV voi best_k
    print(f"\n[4] Huan luyen mo hinh cuoi cung tren toan bo {len(X_cv)} mau voi K={best_k}...")
    if method == "minmax":
        final_scaler = MinMaxScaler()
    else:
        final_scaler = StandardScaler()
    X_cv_scaled = final_scaler.fit_transform(X_cv)
    
    kmeans_final, labels_final, centroids_final = run_kmeans(X_cv_scaled)
    df_cv_copy = df_cv.copy()
    df_cv_copy["cluster_id"] = labels_final
    zoned_map_final = build_zoned_map(df_cv_copy, X_cv_scaled, labels_final, centroids_final)
    
    estimator_final = PositionEstimator(scaler=final_scaler, kmeans_model=kmeans_final, zoned_map=zoned_map_final)
    estimator_final.k_neighbors = best_k

    # 5. Evaluate tren Final Test
    print(f"\n[5] Danh gia tren tap Final Test ({len(X_test)} mau)...")
    y_pred_test = []
    for i in range(len(X_test)):
        res = estimator_final.estimate_position(X_test[i].tolist())
        y_pred_test.append([res["x"], res["y"]])
    y_pred_test = np.array(y_pred_test)

    test_metrics = compute_errors(y_test, y_pred_test)

    # 6. Lap bang tong hop
    print("\n" + "=" * 70)
    print("  BANG TONG HOP SO SANH CÂU HINH K (Validation vs Test)")
    print("=" * 70)
    print(f"  {'Cau hinh K':<15} | {'Val MSE (Trung binh)':<22} | {'Test MSE (Final)':<20}")
    print(f"  {'-'*15}-+-{'-'*22}-+-{'-'*20}")
    
    for k in k_values:
        val_mse_str = f"{avg_k_mse[k]:.4f} m^2"
        test_mse_str = f"{test_metrics['mse']:.4f} m^2" if k == best_k else "---"
        mark = "*" if k == best_k else " "
        print(f"  {mark} K = {k:<10} | {val_mse_str:<22} | {test_mse_str:<20}")

    print("=" * 70)
    print("\nChi tiet Final Test Error cho mo hinh tot nhat:")
    print_metrics(test_metrics, f"FINAL TEST kMkNN voi K={best_k}")

    return {"best_k": best_k, "cv_results": avg_k_mse, "test_metrics": test_metrics}


# ===================================================================
#  CHAY TRUC TIEP
# ===================================================================

if __name__ == "__main__":
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "compare"

    if mode == "compare":
        compare_models()
    elif mode == "full":
        evaluate_full_dataset()
    elif mode == "split":
        evaluate_kmknn_split()
    elif mode == "location":
        evaluate_per_location()
    elif mode == "cv":
        evaluate_cross_validation()
    elif mode == "all":
        compare_models()
        evaluate_per_location()
        evaluate_cross_validation()
    else:
        print("Usage: python -m src.evaluate_model [compare|full|split|location|cv|all]")
