# IMPORT MODULES
from pandas import NaT
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.base import clone
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)
from xgboost import XGBClassifier

import warnings
warnings.filterwarnings('ignore')

# === HELPER ===
# Membuat PreProcessor
def build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop"
    )
    return preprocessor, num_cols, cat_cols

# Membuat Pipeline dengan GPU Acceleration
# Membuat Pipeline dengan GPU Acceleration
def build_pipeline(X_train_full: pd.DataFrame, y_train_full: pd.Series) -> tuple[Pipeline, list[str], list[str]]:
    preprocessor, num_cols, cat_cols = build_preprocessor(X_train_full)

    # --- PERUBAHAN KRUSIAL ---
    # Alih-alih spw = total_negative / total_positive, kita gunakan 1.0 
    # atau angka kecil (misal 2.0 - 3.0) agar model tidak "over-predict" class 1.
    spw = 1.0 
    print(f"-> Scale_Pos_Weight = {spw:.4f} (Disesuaikan untuk menekan False Positif)")

    # Konfigurasi XGBoost agar berjalan di GPU (NVIDIA CUDA)
    xgb_model = XGBClassifier(
        scale_pos_weight=spw,
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        objective="binary:logistic",
        eval_metric="aucpr",
        random_state=42,
        tree_method='hist',  # Diperlukan untuk akselerasi GPU modern
        device='cuda',       # Memaksa XGBoost berjalan penuh di GPU Anda
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", xgb_model),
    ])

    return pipeline, num_cols, cat_cols

# Mencari Threshold terbaik
def find_best_threshold(y_true: pd.Series, y_proba: np.ndarray, thresholds: np.ndarray, target_precision: float = 0.90) -> tuple[float, pd.DataFrame]:
    rows = []

    for thr in thresholds:
        y_pred = (y_proba >= thr).astype(int)
        rows.append({
            "threshold": float(thr),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
        })

    threshold_df = pd.DataFrame(rows)

    # --- PERUBAHAN KRUSIAL: Filter threshold yang memenuhi target precision ---
    valid_thresholds = threshold_df[threshold_df['precision'] >= target_precision]

    if not valid_thresholds.empty:
        # Jika ada yang tembus 90% precision, pilih yang Recall-nya paling besar dari opsi tersebut
        best_threshold_row = valid_thresholds.sort_values(by="recall", ascending=False).iloc[0]
        best_threshold = float(best_threshold_row["threshold"])
        print(f"-> Ditemukan threshold {best_threshold:.2f} yang memenuhi Target Precision {target_precision*100}%")
    else:
        # Jika target 90% tidak tercapai, cari threshold dengan precision tertinggi yang ada
        best_threshold_row = threshold_df.sort_values(by="precision", ascending=False).iloc[0]
        best_threshold = float(best_threshold_row["threshold"])
        print(f"-> Target precision tidak tercapai. Memilih threshold tertinggi: {best_threshold:.2f}")

    # Sort final dataframe untuk display
    threshold_df = threshold_df.sort_values(by="precision", ascending=False).reset_index(drop=True)

    return best_threshold, threshold_df

# OOF (Out-of-Fold) Probabilities
def get_oof_probabilities(pipeline: Pipeline, X_train_full: pd.DataFrame, y_train_full: pd.Series, cv: StratifiedKFold) -> np.ndarray:
    oof_proba = np.zeros(len(X_train_full), dtype=float)

    for fold_idx, (train_idx, valid_idx) in enumerate(cv.split(X_train_full, y_train_full), start=1):
        X_tr = X_train_full.iloc[train_idx]
        y_tr = y_train_full.iloc[train_idx]
        X_val = X_train_full.iloc[valid_idx]

        fold_pipeline = clone(pipeline)
        fold_pipeline.fit(X_tr, y_tr)

        oof_proba[valid_idx] = fold_pipeline.predict_proba(X_val)[:, 1]
        print(f"-> Fold {fold_idx} selesai menggunakan GPU untuk OOF probability.")

    return oof_proba

# === Main Model AI ===
def main():
    print("="*50)
    print("XGBoost Supervised Learning Pipeline untuk Fraud Detection (GPU)")
    print("="*50)

# 1. LOAD DATASET SECARA LOKAL
    file_path = "data/processed/data_klaim_labeled_final.parquet"
    print(f"\n[1] Membaca dataset langsung dari folder: {file_path}")
    try:
        df = pd.read_parquet(file_path, engine='pyarrow')
    except Exception as e:
        print(f"Error gagal membaca dataset. Apakah file '{file_path}' ada di folder ini? Detail: {e}")
        return

# 2. Cleaning data AND PreProcessing
    print("\n[2] Mengecek informasi data dan mensetup Target Label...")
    print(f"Ukuran Data: {df.shape[0]} Baris, {df.shape[1]} Kolom")

    if 'label' in df.columns:
        print("-> Kolom 'label' ditemukan. Mengatur nilai ke numerik (fraud=1, non-fraud=0).")
        if df['label'].dtype == 'object' or str(df['label'].dtype) == 'category':
            df['target'] = df['label'].map({'fraud': 1, 'non-fraud': 0})
        else:
            df['target'] = df['label']
        df.drop(columns=['label'], inplace=True)
    elif 'Is_Fraud' in df.columns:
        print("-> Kolom 'label' tidak ada, namun 'Is_Fraud' ditemukan. Menjadikannya sebagai target.")
        df['target'] = df['Is_Fraud']
        df.drop(columns=['Is_Fraud'], inplace=True)
    else:
        print("-> [ERROR] Kolom target tidak ditemukan di dataframe. Cek kembali schema data.")
        return

    missing_ratio = (df.isnull().sum() / len(df)).sort_values(ascending=False)
    print(f"Sekilas kolom dengan Missing Values tertinggi (Top 3):\n{missing_ratio.head(3)}")

    datetime_cols = df.select_dtypes(include=['datetime', 'datetimetz']).columns
    if len(datetime_cols) > 0:
        for c in datetime_cols:
            is_nat = df[c].isna()
            df[c] = df[c].astype('int64') // 10**9
            df.loc[is_nat, c] = 0

    print("\n[3] Memisahkan Fitur (X) dan Target (y)...")

    # Kolom data leak dihilangkan sebelum training
    cols_to_drop = [
        'Klaim_Disetujui_BPJS', 'Klaim_Diajukan_RS',
        'Fraud_Confidence_Index', 'Alasan_Fraud',
        'ID_Peserta', 'ID_Kunjungan', 'ID_Klaim_SEP', 'ID_Faskes_Asal_Rujukan',
        'Feat_H2_Phantom_Prosedur_Khusus', 'Feat_H2_Phantom_Protesis',
        'Feat_H2_Phantom_Pemeriksaan_Khusus', 'Feat_H2_Phantom_Obat_Khusus',
        'Feat_H3_Komorbiditas_Mismatch', 'Feat_H5_Upcoding_Severity',
        'Feat_H7_Topup_Tanpa_Dx', 'Feat_H9_Topup_Dominan',
        'Feat_H10_Severity_Tanpa_Periksa', 'Feat_H11_Outlier_Tarif',
        'Feat_H12_Heavy_Markup', 'Feat_RS_Upcoding_Rate', 'IF_Anomaly_Score'
    ]

    df_clean = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors='ignore')
    X = df_clean.drop(columns=['target'])
    y = df_clean['target']
    print(f"Jumlah Fitur: {X.shape[1]}")

# 4. STRATIFIED DATA SPLIT SECARA LOKAL
    print("\n[4] Melakukan Train-Test Split (80:20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print(f"Distribusi Train : fraud={sum(y_train==1)}, non-fraud={sum(y_train==0)}")
    print(f"Distribusi Test  : fraud={sum(y_test==1)}, non-fraud={sum(y_test==0)}")

    print(f"-> Mengekspor 'dataset_train.parquet' dan 'dataset_test.parquet' ke data/processed/")
    
    df_train_out = X_train.copy()
    df_train_out['target'] = y_train
    df_train_out.to_parquet("data/processed/dataset_train.parquet", index=False)
 
    df_test_out = X_test.copy()
    df_test_out['target'] = y_test
    df_test_out.to_parquet("data/processed/dataset_test.parquet", index=False)

# 5. Build Pipeline
    print("\n[5] Build Pipeline")
    pipeline, num_cols, cat_cols = build_pipeline(X_train, y_train)

# 6. Cross-Validation
    print("\n[6] Melakukan Cross-Validation (k=5) menggunakan GPU...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "f1" : "f1",
        "precision" : "precision",
        "recall" : "recall",
        "roc_auc" : "roc_auc",
        "pr_auc" : "average_precision"
    }
    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
        n_jobs=1
    )

# 7. TRAINING MODEL (GPU Accelerated)
    print("\n[7] Training Model via GPU")
    oof_proba = get_oof_probabilities(pipeline, X_train, y_train, cv)
    thresholds = np.arange(0.1, 0.95, 0.01)
    best_threshold, threshold_df = find_best_threshold(y_train, oof_proba, thresholds)
    print(f"\nThreshold Terbaik [Yang Dipilih]: {best_threshold:.2f}")

    pipeline.fit(X_train, y_train)
    print("Training Selesai di Perangkat GPU!\n")

# 8. Testing
    print("[8] Melakukan Prediksi Probabilitas pada Data Test")
    y_test_probas = pipeline.predict_proba(X_test)[:, 1]
    y_test_pred = (y_test_probas >= best_threshold).astype(int)

# 9. EVALUASI METRIK
    print("\n" + "="*50)
    print("HASIL PENGUJIAN MODEL PADA BERBAGAI THRESHOLD")
    print("="*50)

    roc_auc = roc_auc_score(y_test, y_test_probas)
    pr_auc = average_precision_score(y_test, y_test_probas)
    print(f"[*] ROC-AUC Score keseluruhan : {roc_auc:.4f}")
    print(f"[*] PR-AUC Score keseluruhan  : {pr_auc:.4f}\n")
    
    f1 = f1_score(y_test, y_test_pred, zero_division=0)
    precision = precision_score(y_test, y_test_pred, zero_division=0)
    recall = recall_score(y_test, y_test_pred, zero_division=0)

    print("\n===== FINAL TEST RESULTS =====")
    print(f"Threshold final : {best_threshold:.2f}")
    print(f"ROC-AUC         : {roc_auc:.4f}")
    print(f"PR-AUC          : {pr_auc:.4f}")
    print(f"Precision       : {precision:.4f}")
    print(f"Recall          : {recall:.4f}")
    print(f"F1-Score        : {f1:.4f}")

    cm = confusion_matrix(y_test, y_test_pred)
    print("\nConfusion Matrix:")
    print(f"[[ True Negatif ({cm[0][0]})\tFalse Positif ({cm[0][1]}) ]]")
    print(f" [ False Negatif ({cm[1][0]})\tTrue Positif  ({cm[1][1]}) ]]")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_test_pred,
        target_names=["non-fraud (0)", "fraud (1)"],
        zero_division=0
    ))

    thresholds_to_test = [0.3, 0.5, 0.7]
    for threshold in thresholds_to_test:
        y_pred_thresh = (y_test_probas >= threshold).astype(int)
        print(f"\n--- EVALUASI PADA THRESHOLD = {threshold} ---")
        cm = confusion_matrix(y_test, y_pred_thresh)
        print("Confusion Matrix:")
        print(f"[[ True Negatif ({cm[0][0]})\tFalse Positif ({cm[0][1]}) ]]")
        print(f" [ False Negatif ({cm[1][0]})\tTrue Positif  ({cm[1][1]}) ]]")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred_thresh, target_names=['non-fraud (0)', 'fraud (1)']))

# 10. FEATURE IMPORTANCE
    print("\n[10] Top 10 Feature Importance")
    all_features = num_cols + cat_cols
    importances = pipeline.named_steps["classifier"].feature_importances_

    feat_imp_df = pd.DataFrame({
        "Feature": all_features,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False)

    print(feat_imp_df.head(10).to_string(index=False))

# 12. SHAP ANALYSIS
    def run_shap_analysis():
        print("\n[12] EXPLAINABLE AI (XAI) - Membangun Analisis SHAP...")
        try:
            import shap
            import matplotlib.pyplot as plt

            model_xgb = pipeline.named_steps['classifier']
            preprocessor_xgb = pipeline.named_steps['preprocessor']

            sample_size = min(150000, len(X_test))
            print(f"-> Melakukan kuantisasi terhadap {sample_size} sampel Data Test secara acak...")
            X_test_samp = X_test.sample(n=sample_size, random_state=42)
            X_test_samp_processed = preprocessor_xgb.transform(X_test_samp)
            X_test_samp_processed_df = pd.DataFrame(
                X_test_samp_processed,
                columns=all_features
            )
            # TreeExplainer berjalan sangat cepat dengan model yang dilatih di GPU
            explainer = shap.TreeExplainer(model_xgb)
            shap_values = explainer.shap_values(X_test_samp_processed_df)

            print("=== SHAP Summary Plot ===")
            plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values, X_test_samp_processed_df, show=False)

            plot_filename = "models/shap_summary_plot.png"
            plt.tight_layout()
            plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Gambar Interpretasi SHAP berhasil disimpan dengan nama: '{plot_filename}'")

        except ImportError:
            print("[!] LIBRARY 'shap' BELUM TERINSTALL. Silakan jalankan: pip install shap")
        except Exception as e:
            print(f"[!] SHAP gagal di-render. Error detail: {e}")

    run_shap_analysis()

# 14. SAVING
    model_filename = 'models/xgboost_fraud_model_pipeline.joblib'
    print(f"\n[14] Menyimpan kombinasi Model XGBoost beserta preprocessor ke '{model_filename}'")
    joblib.dump(pipeline, model_filename)
    print("Misi Selesai. Sistem Supervised Learning + SHAP di GPU Sukses!")

if __name__ == "__main__":
    main()