"""
I-KLAIM Inference Engine
========================
This script provides the tools and steps to perform machine learning inference using 
the trained XGBoost fraud detection model ('xgboost_fraud_model_pipeline.joblib').

Supported Modes:
1. Batch Prediction: Load a dataset (Parquet or CSV), preprocess the columns, run the model, and save predictions.
2. Single-Record Prediction: Pass a dictionary representing a single claim and get immediate predictions.
3. Interactive Demo: Run this script directly (`python Inference.py`) to test it on sample data.

Key Inference Steps:
1. Load Model Pipeline: Load the joblib pipeline containing the preprocessor and the classifier.
2. Preprocess Input Data: 
   - Parse date strings into datetime objects.
   - Calculate 'Lama_Dirawat' (Length of Stay) if not already present.
   - Convert date columns ('Tgl_Masuk', 'Tgl_Pulang') to Unix timestamps (seconds) as expected by the model.
   - Keep only the 43 required features in the correct order, filling any missing features with NaN.
3. Apply Probability Threshold: Apply the optimal decision threshold (default: 0.47) to classify claims.
"""

import os
import argparse
import joblib
import pandas as pd
import numpy as np
import warnings
import shap

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# The 43 features expected by the trained ColumnTransformer in xgboost_fraud_model_pipeline.joblib
REQUIRED_FEATURES = [
    'Bobot_Faktor', 'Tgl_Masuk', 'Tgl_Pulang', 'Provinsi_RS', 'Provinsi_RS_New', 'KabKota_RS', 
    'Kepemilikan_RS', 'Jenis_Faskes_RS', 'Tipe_Kelas_RS', 'Tingkat_Pelayanan', 'Poli_Tujuan', 
    'Jenis_Peserta', 'Kelas_Perawatan', 'Status_Pulang', 'Kode_ICD10_Utama', 'Kode_ICD10_Sekunder_1', 
    'Kode_ICD10_Sekunder_2', 'Kode_ICD10_Sekunder_3', 'KODE_INACBG', 'Kategori_CMG', 'Jenis_Kasus', 
    'Spesifikasi_Kasus', 'Tingkat_Keparahan', 'Provinsi_Perujuk', 'Provinsi_Perujuk_New', 
    'KabKota_Perujuk', 'Kepemilikan_Perujuk', 'Jenis_Faskes_Perujuk', 'Tipe_Faskes_Perujuk', 
    'Tindakan_ICD9CM', 'Regional_Tarif', 'Tarif_Dasar_INACBG', 'Kode_Sub_Akut', 'Tarif_Sub_Akut', 
    'Kode_Prosedur_Khusus', 'Tarif_Prosedur_Khusus', 'Kode_Protesis', 'Tarif_Protesis', 
    'Kode_Pemeriksaan_Khusus', 'Tarif_Pemeriksaan_Khusus', 'Kode_Obat_Khusus', 'Tarif_Obat_Khusus', 
    'Lama_Dirawat'
]

# The default threshold chosen during model training to balance precision and recall
DEFAULT_THRESHOLD = 0.47

class FraudInference:
    def __init__(self, model_path: str = 'models/xgboost_fraud_model_pipeline.joblib'):
        """
        Initializes the inference engine by loading the saved model pipeline.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file '{model_path}' not found! Please run 'training.py' first to train and save the model."
            )
        print(f"-> Loading model pipeline from: {model_path} ...")
        self.pipeline = joblib.load(model_path)
        print("[OK] Model pipeline loaded successfully!")

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocesses raw data to match the format of the training dataset:
        1. Converts date columns to datetimes.
        2. Calculates 'Lama_Dirawat' (Length of Stay) if missing.
        3. Converts dates to Unix timestamps (integers representing seconds since epoch).
        4. Reorders and filters columns to exactly match REQUIRED_FEATURES.
        """
        df_clean = df.copy()

        # 1. Convert Date Columns to datetime
        for col in ["Tgl_Masuk", "Tgl_Pulang"]:
            if col in df_clean.columns:
                df_clean[col] = pd.to_datetime(df_clean[col], errors='coerce')

        # 2. Calculate 'Lama_Dirawat' (Length of Stay) if it is missing
        if "Lama_Dirawat" not in df_clean.columns or df_clean["Lama_Dirawat"].isnull().all():
            if "Tgl_Masuk" in df_clean.columns and "Tgl_Pulang" in df_clean.columns:
                print("-> 'Lama_Dirawat' is missing. Computing it from 'Tgl_Masuk' and 'Tgl_Pulang'...")
                # Difference in days + 1, minimum value is 1
                df_clean["Lama_Dirawat"] = (df_clean["Tgl_Pulang"] - df_clean["Tgl_Masuk"]).dt.days + 1
                df_clean["Lama_Dirawat"] = df_clean["Lama_Dirawat"].clip(lower=1).fillna(1).astype(int)
            else:
                # If no date columns are present, default to 1 day
                df_clean["Lama_Dirawat"] = 1

        # 3. Convert Datetime objects to Unix timestamps (integers)
        datetime_cols = df_clean.select_dtypes(include=['datetime', 'datetimetz']).columns
        for c in datetime_cols:
            # Convert datetime to numeric (nanoseconds), divide by 10**9 to get seconds,
            # fill missing values (NaT/NaN) with 0, and cast to int64
            df_clean[c] = (pd.to_numeric(df_clean[c], errors='coerce') // 10**9).fillna(0).astype('int64')

        # 4. Fill missing features and reorder to match model specifications
        for col in REQUIRED_FEATURES:
            if col not in df_clean.columns:
                # Add missing column with NaN
                df_clean[col] = np.nan

        # Select and arrange the columns in the exact order required by the preprocessor
        return df_clean[REQUIRED_FEATURES]

    def predict_probas(self, df: pd.DataFrame) -> np.ndarray:
        """
        Preprocesses the input DataFrame and predicts the fraud probability (0.0 to 1.0) for each claim.
        """
        # Align features
        df_processed = self.preprocess(df)
        # Run prediction probabilities from classifier
        return self.pipeline.predict_proba(df_processed)[:, 1]

    def predict(self, df: pd.DataFrame, threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
        """
        Performs full prediction on a DataFrame. Returns a new DataFrame with predictions appended:
        - 'fraud_probability': Probability score from XGBoost (0.0 - 1.0)
        - 'predicted_label': Binary prediction (1 = Fraud, 0 = Non-Fraud/Aman) based on the threshold
        """
        df_result = df.copy()
        
        # Calculate probabilities
        probabilities = self.predict_probas(df)
        df_result['fraud_probability'] = probabilities
        
        # Apply classification threshold
        df_result['predicted_label'] = (probabilities >= threshold).astype(int)
        
        return df_result

    def predict_record(self, record: dict, threshold: float = DEFAULT_THRESHOLD) -> dict:
        """
        Predicts fraud for a single claim represented as a Python dictionary.
        Returns the original record with 'fraud_probability' and 'predicted_label' added.
        """
        df_single = pd.DataFrame([record])
        df_predicted = self.predict(df_single, threshold=threshold)
        return df_predicted.iloc[0].to_dict()

    def explain_record(self, record: dict, top_n: int = 3) -> dict:
        """
        Predicts fraud for a single record and returns the top N reasons
        why the model thinks it is fraud using SHAP values.
        """
        # 1. Convert single record to the exact preprocessed format required
        df_single = pd.DataFrame([record])
        df_processed = self.preprocess(df_single)
        
        # 2. Extract components from joblib pipeline
        preprocessor = self.pipeline.named_steps['preprocessor']
        classifier = self.pipeline.named_steps['classifier']
        
        # 3. Transform the processed dataframe to its numeric/encoded array representation
        df_preprocessed = preprocessor.transform(df_processed)
        
        # Determine dynamic features outputted by the preprocessor (num + cat order)
        num_cols = df_processed.select_dtypes(include=["number"]).columns.tolist()
        cat_cols = df_processed.select_dtypes(exclude=["number"]).columns.tolist()
        all_features = num_cols + cat_cols
        
        # 4. Initialize SHAP TreeExplainer on the trained classifier
        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer.shap_values(df_preprocessed)
        
        # Extract raw array if it is a SHAP Explanation object
        if hasattr(shap_values, "values"):
            shap_vals_array = shap_values.values
        else:
            shap_vals_array = shap_values

        # Handle SHAP output format variances across library versions
        if isinstance(shap_vals_array, list):
            # Index 1 corresponds to the "Fraud" class
            record_impacts = shap_vals_array[1][0]
        elif len(shap_vals_array.shape) == 3:
            # Shape: (n_samples, n_features, n_classes), select sample 0 and class 1
            record_impacts = shap_vals_array[0, :, 1]
        else:
            # Shape: (n_samples, n_features), select sample 0
            record_impacts = shap_vals_array[0]
            
        # 5. Map the calculated impacts back to their correct feature names
        feature_reasons = list(zip(all_features, record_impacts))
        
        # 6. Separate reasons pushing toward Fraud (+)
        fraud_drivers = [res for res in feature_reasons if res[1] > 0]
        # Sort highest positive impact first
        fraud_drivers = sorted(fraud_drivers, key=lambda x: x[1], reverse=True)
        
        # 7. Format the top N reasons cleanly
        reasons_output = []
        for i, (feature, impact) in enumerate(fraud_drivers[:top_n]):
            actual_val = record.get(feature, "Unknown")
            reasons_output.append({
                "rank": i + 1,
                "feature": feature,
                "value_provided": actual_val,
                "impact_score": float(impact)
            })
            
        return {
            "fraud_probability": float(self.predict_probas(df_single)[0]),
            "top_reasons": reasons_output
        }


def main():
    parser = argparse.ArgumentParser(description="I-KLAIM Model Inference CLI")
    parser.add_argument('--input', type=str, help="Path to input data (CSV or Parquet)")
    parser.add_argument('--output', type=str, help="Path to save predictions (CSV or Parquet)")
    parser.add_argument('--threshold', type=float, default=DEFAULT_THRESHOLD, 
                        help=f"Classification threshold (default: {DEFAULT_THRESHOLD})")
    
    args = parser.parse_args()

    # Determine if running CLI or default interactive demo
    if args.input:
        # Batch Mode
        if not args.output:
            print("[ERROR] Please provide '--output' path when specifying '--input'.")
            return

        print(f"=== Starting Batch Inference (Threshold: {args.threshold}) ===")
        # Load engine
        engine = FraudInference()

        # Load file
        print(f"-> Reading input file: {args.input} ...")
        if args.input.endswith('.csv'):
            df = pd.read_csv(args.input)
        elif args.input.endswith('.parquet'):
            df = pd.read_parquet(args.input)
        else:
            print("[ERROR] Input file format not supported. Use .csv or .parquet.")
            return

        print(f"-> Input shape: {df.shape[0]} rows, {df.shape[1]} columns")

        # Run predictions
        results_df = engine.predict(df, threshold=args.threshold)

        # Save file
        print(f"-> Saving predictions to: {args.output} ...")
        if args.output.endswith('.csv'):
            results_df.to_csv(args.output, index=False)
        elif args.output.endswith('.parquet'):
            results_df.to_parquet(args.output, index=False)
        else:
            print("[ERROR] Output file format not supported. Use .csv or .parquet.")
            return
        
        print("[SUCCESS] Batch prediction complete!")

    else:
        # Demo / Test Mode
        print("="*65)
        print("               I-KLAIM INFERENCE INTERACTIVE DEMO")
        print("="*65)
        print("\n[Step 1] Initializing inference engine...")
        engine = FraudInference()

        # Check if dataset_test.parquet exists for demo
        test_file = 'data/processed/dataset_test.parquet'
        if os.path.exists(test_file):
            print(f"\n[Step 2] Loading sample records from '{test_file}'...")
            sample_df = pd.read_parquet(test_file).sample(n=5, random_state=42)
            
            # Drop target if it exists, so we don't cheat
            actual_labels = None
            if 'target' in sample_df.columns:
                actual_labels = sample_df['target'].tolist()
                sample_df = sample_df.drop(columns=['target'])
            
            print(f"-> Loaded {len(sample_df)} sample claims.")

            print("\n[Step 3] Running prediction on samples...")
            predictions_df = engine.predict(sample_df, threshold=DEFAULT_THRESHOLD)

            print("\n[Step 4] Results Summary with SHAP Explanations:")
            for idx, (_, row) in enumerate(predictions_df.iterrows()):
                print("-"*50)
                print(f"Claim #{idx + 1}")
                print(f"  Faskes Jenis       : {row.get('Jenis_Faskes_RS', 'N/A')}")
                print(f"  Poli Tujuan        : {row.get('Poli_Tujuan', 'N/A')}")
                print(f"  Tindakan ICD9CM    : {row.get('Tindakan_ICD9CM', 'N/A')}")
                print(f"  Tarif INACBG       : Rp {row.get('Tarif_Dasar_INACBG', 0):,.2f}")
                print(f"  Lama Dirawat       : {row.get('Lama_Dirawat', 1)} hari")
                print(f"  Fraud Probability  : {row['fraud_probability']:.4%}")
                status = "FRAUD" if row['predicted_label'] == 1 else "AMAN (Non-Fraud)"
                print(f"  Prediction Verdict : {status} (Threshold: {DEFAULT_THRESHOLD})")
                if actual_labels is not None:
                    actual = "FRAUD" if actual_labels[idx] == 1 else "AMAN"
                    print(f"  Actual Label       : {actual}")
                
                # Fetch and print SHAP explanations
                explanation = engine.explain_record(row.to_dict(), top_n=3)
                print("  Top SHAP Drivers for Fraud:")
                for reason in explanation["top_reasons"]:
                    print(f"    - Rank {reason['rank']}: Feature '{reason['feature']}' (Value: {reason['value_provided']}) -> Impact: {reason['impact_score']:.4f}")
            print("-"*50)
        else:
            print(f"\n[Step 2] '{test_file}' not found. Running prediction on a manual dummy record...")
            dummy_record = {
                'Bobot_Faktor': 78.1,
                'Tgl_Masuk': '2026-06-01',
                'Tgl_Pulang': '2026-06-03',
                'Provinsi_RS': 'SUMATERA SELATAN',
                'Provinsi_RS_New': 'SUMATERA SELATAN',
                'KabKota_RS': 'KOTA PALEMBANG',
                'Kepemilikan_RS': 'Swasta',
                'Jenis_Faskes_RS': 'Rumah sakit',
                'Tipe_Kelas_RS': 'RS Swasta Setara Type C',
                'Tingkat_Pelayanan': 'RJTL',
                'Poli_Tujuan': 'BED',
                'Jenis_Peserta': 'PPU',
                'Kelas_Perawatan': 'Kelas 3',
                'Status_Pulang': 'Sehat',
                'Kode_ICD10_Utama': 'Z48',
                'Kode_ICD10_Sekunder_1': 'Z489',
                'Kode_ICD10_Sekunder_2': 'Z48',
                'Kode_ICD10_Sekunder_3': 'Z489',
                'KODE_INACBG': 'Z-3-27-0',
                'Kategori_CMG': 'Z. Factors influencing health status &',
                'Jenis_Kasus': 'Prosedur Signifikan Rawat Jalan',
                'Spesifikasi_Kasus': 27,
                'Tingkat_Keparahan': 0,
                'Provinsi_Perujuk': 'SUMATERA SELATAN',
                'Provinsi_Perujuk_New': 'SUMATERA SELATAN',
                'KabKota_Perujuk': 'KOTA PALEMBANG',
                'Kepemilikan_Perujuk': 'Swasta',
                'Jenis_Faskes_Perujuk': 'Rumah sakit',
                'Tipe_Faskes_Perujuk': 'RS SWASTA SETARA TYPE C',
                'Tindakan_ICD9CM': '9357',
                'Regional_Tarif': 'regional 4',
                'Tarif_Dasar_INACBG': 206500,
                'Tarif_Sub_Akut': 0,
                'Tarif_Prosedur_Khusus': 0,
                'Tarif_Protesis': 0,
                'Tarif_Pemeriksaan_Khusus': 0,
                'Tarif_Obat_Khusus': 0
            }
            result = engine.predict_record(dummy_record)
            print("\n[Step 3] Dummy Claim Prediction Output:")
            print(f"  Fraud Probability  : {result['fraud_probability']:.4%}")
            status = "FRAUD" if result['predicted_label'] == 1 else "AMAN (Non-Fraud)"
            print(f"  Prediction Verdict : {status} (Threshold: {DEFAULT_THRESHOLD})")
            
            # Show explanation for dummy record
            explanation = engine.explain_record(dummy_record, top_n=3)
            print("  Top SHAP Drivers for Fraud:")
            for reason in explanation["top_reasons"]:
                print(f"    - Rank {reason['rank']}: Feature '{reason['feature']}' (Value: {reason['value_provided']}) -> Impact: {reason['impact_score']:.4f}")

if __name__ == '__main__':
    main()
