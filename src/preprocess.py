"""
BPJS Fraud Detection — Comprehensive Labeling Engine
=====================================================
Menggabungkan kelebihan Script 1 (Isolation Forest) dan Script 2 (Heuristics)
dengan perbaikan pada:
  - Schema mismatch (kolom Deskripsi yang tidak ada)
  - Threshold bertingkat (bukan "any rule = fraud")
  - Isolation Forest dengan lebih banyak fitur
  - Weighted scoring dengan konfidensisi berlapis
  - Validasi Status_Pulang & Tingkat_Pelayanan yang eksplisit
  - Output audit trail lengkap
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
import gc
import os
import warnings
import time
import sys

warnings.filterwarnings("ignore")

# =============================================================================
# KONFIGURASI — PATH LOKAL SEDERHANA
# =============================================================================

CONFIG = {
    # File paths sederhanakan tanpa dependensi Google Drive
    "input_file": "data/raw/data_klaim_clean.parquet",
    "output_file": "data/processed/data_klaim_labeled_final.parquet",
    "audit_file": "data/audit/fraud_audit_sample.csv",

    # --- Threshold scoring ---
    "HIGH_CONFIDENCE_THRESHOLD": 0.80,
    "MID_CONFIDENCE_THRESHOLD":  0.55,

    # --- Isolation Forest ---
    "if_contamination": 0.02,
    "if_n_estimators": 200,
    "if_score_weight": 0.25,   # Bobot IF terhadap skor akhir

    # --- BPJS kode mapping ---
    "STATUS_PULANG_SEMBUH":     ["1"],
    "TINGKAT_PELAYANAN_INAP": ["1"],

    # --- ICD-10 lists untuk H3 (comorbidity mismatch) ---
    "ICD10_RINGAN" : [
        'A02', 'A04', 'A05', 'A06', 'A07', 'A08', 'A09', 'A38', 'A59', 'A68',
        'B00', 'B01', 'B02', 'B05', 'B07', 'B08', 'B19', 'B30', 'B33', 'B34', 'B35', 'B36', 'B37', 'B50', 'B51', 'B82', 'B86', 'B90', 'B95', 'B99',
        'F01', 'F03', 'F05', 'F06', 'F09', 'F13', 'F14', 'F19', 'F23', 'F28', 'F29', 'F31', 'F32', 'F33', 'F40', 'F41', 'F42', 'F43', 'F45', 'F48', 'F51', 'F52', 'F60', 'F80', 'F82', 'F84', 'F88', 'F90', 'F91', 'F98', 'F99',
        'H00', 'H01', 'H02', 'H04', 'H05', 'H10', 'H11', 'H13', 'H15', 'H16', 'H18', 'H20', 'H21', 'H22', 'H25', 'H26', 'H27', 'H28', 'H30', 'H34', 'H35', 'H36', 'H43', 'H46', 'H47', 'H48', 'H49', 'H50', 'H51', 'H52', 'H53', 'H54', 'H55', 'H57', 'H58', 'H59', 'H60', 'H61', 'H65', 'H66', 'H68', 'H69', 'H70', 'H72', 'H73', 'H74', 'H75', 'H80', 'H81', 'H82', 'H83', 'H90', 'H91', 'H92', 'H93', 'H95',
        'J00', 'J01', 'J02', 'J03', 'J04', 'J05', 'J06', 'J09', 'J30', 'J31', 'J32', 'J33', 'J34', 'J35', 'J36', 'J37', 'J38', 'J39',
        'K00', 'K01', 'K02', 'K03', 'K04', 'K05', 'K06', 'K07', 'K08', 'K09', 'K11', 'K12', 'K13', 'K14', 'K29', 'K30',
        'L00', 'L01', 'L02', 'L03', 'L04', 'L08', 'L10', 'L11', 'L13', 'L20', 'L21', 'L23', 'L25', 'L26', 'L27', 'L28', 'L29', 'L30', 'L40', 'L44', 'L45', 'L50', 'L51', 'L52', 'L53', 'L54', 'L55', 'L60', 'L63', 'L65', 'L66', 'L70', 'L72', 'L74', 'L80', 'L81', 'L82', 'L84', 'L85', 'L88', 'L90', 'L91', 'L95', 'L97', 'L98', 'L99',
        'M00', 'M01', 'M02', 'M10', 'M13', 'M14', 'M15', 'M21', 'M22', 'M23', 'M24', 'M25', 'M53', 'M54', 'M60', 'M65', 'M67', 'M70', 'M72', 'M75', 'M76', 'M77', 'M79', 'M95', 'M99',
        'R00', 'R01', 'R02', 'R03', 'R04', 'R05', 'R06', 'R07', 'R09', 'R10', 'R11', 'R12', 'R13', 'R14', 'R15', 'R16', 'R17', 'R18', 'R19', 'R20', 'R21', 'R22', 'R23', 'R25', 'R26', 'R27', 'R30', 'R31', 'R32', 'R33', 'R35', 'R41', 'R42', 'R43', 'R44', 'R47', 'R49', 'R50', 'R51', 'R52', 'R53', 'R54', 'R55', 'R56', 'R58', 'R59', 'R60', 'R61', 'R62', 'R63', 'R68', 'R73', 'R79', 'R80', 'R87', 'R90', 'R91', 'R94', 'R99',
        'V09', 'V35', 'V37', 'V38', 'V39', 'W11', 'W19', 'W22', 'W46', 'W54', 'W55', 'W57', 'W59', 'W69', 'X20', 'Y58', 'Y83',
        'Z00', 'Z01', 'Z02', 'Z03', 'Z04', 'Z08', 'Z09', 'Z10', 'Z11', 'Z12', 'Z13', 'Z20', 'Z21', 'Z22', 'Z24', 'Z30', 'Z32', 'Z33', 'Z34', 'Z35', 'Z36', 'Z37', 'Z39', 'Z46', 'Z47', 'Z48', 'Z49', 'Z50', 'Z51', 'Z53', 'Z54', 'Z71', 'Z74', 'Z75', 'Z82', 'Z83', 'Z85', 'Z86', 'Z87', 'Z88', 'Z89', 'Z90', 'Z91', 'Z93', 'Z95', 'Z96', 'Z97', 'Z98', 'Z99'
    ],
    "ICD10_BERAT" : [
        'A00', 'A01', 'A15', 'A16', 'A17', 'A18', 'A19', 'A20', 'A23', 'A30', 'A31', 'A33', 'A35', 'A37', 'A39', 'A40', 'A41', 'A48', 'A49', 'A51', 'A52', 'A54', 'A63', 'A66', 'A74', 'A75', 'A77', 'A78', 'A80', 'A82', 'A83', 'A88', 'A90', 'A91', 'A92', 'A95', 'A98', 'A99',
        'B15', 'B16', 'B17', 'B18', 'B20', 'B22', 'B25', 'B26', 'B54', 'B58', 'B69', 'B76', 'B77', 'B83',
        'C00', 'C01', 'C02', 'C05', 'C07', 'C09', 'C11', 'C12', 'C15', 'C16', 'C18', 'C19', 'C20', 'C21', 'C22', 'C26', 'C30', 'C31', 'C34', 'C38', 'C40', 'C41', 'C44', 'C48', 'C49', 'C50', 'C52', 'C53', 'C54', 'C56', 'C57', 'C60', 'C61', 'C64', 'C67', 'C69', 'C71', 'C73', 'C76', 'C77', 'C79', 'C80', 'C81', 'C82', 'C85', 'C88', 'C90', 'C91', 'C92', 'C95',
        'D02', 'D03', 'D04', 'D05', 'D06', 'D07', 'D10', 'D11', 'D12', 'D13', 'D14', 'D15', 'D16', 'D17', 'D18', 'D21', 'D22', 'D23', 'D24', 'D25', 'D26', 'D27', 'D28', 'D29', 'D30', 'D31', 'D32', 'D33', 'D34', 'D35', 'D36', 'D38', 'D40', 'D41', 'D45', 'D46', 'D47', 'D48', 'D50', 'D51', 'D52', 'D53', 'D56', 'D59', 'D60', 'D61', 'D63', 'D64', 'D66', 'D68', 'D69', 'D75', 'D80', 'D84',
        'E00', 'E01', 'E03', 'E04', 'E05', 'E06', 'E07', 'E10', 'E11', 'E12', 'E13', 'E14', 'E16', 'E21', 'E23', 'E24', 'E28', 'E40', 'E43', 'E45', 'E46', 'E50', 'E64', 'E73', 'E74', 'E75', 'E78', 'E79', 'E85', 'E86', 'E87', 'E88', 'E89',
        'F20', 'F70',
        'G00', 'G03', 'G04', 'G06', 'G12', 'G20', 'G21', 'G23', 'G25', 'G31', 'G32', 'G40', 'G41', 'G43', 'G44', 'G45', 'G46', 'G47', 'G50', 'G51', 'G54', 'G55', 'G56', 'G57', 'G58', 'G59', 'G60', 'G62', 'G63', 'G71', 'G72', 'G80', 'G81', 'G82', 'G83', 'G90', 'G91', 'G93', 'G95', 'G96', 'G98', 'G99',
        'H32', 'H33', 'H40', 'H44',
        'I01', 'I08', 'I09', 'I10', 'I11', 'I12', 'I13', 'I15', 'I20', 'I21', 'I24', 'I25', 'I27', 'I31', 'I33', 'I35', 'I36', 'I42', 'I44', 'I45', 'I46', 'I47', 'I48', 'I49', 'I50', 'I51', 'I60', 'I61', 'I62', 'I63', 'I64', 'I69', 'I70', 'I71', 'I72', 'I73', 'I78', 'I80', 'I82', 'I84', 'I85', 'I86', 'I87', 'I95', 'I97', 'I99',
        'J11', 'J12', 'J15', 'J18', 'J20', 'J21', 'J22', 'J40', 'J42', 'J43', 'J44', 'J45', 'J46', 'J65', 'J67', 'J68', 'J69', 'J80', 'J81', 'J86', 'J90', 'J91', 'J92', 'J93', 'J94', 'J95', 'J96', 'J98',
        'K20', 'K21', 'K22', 'K25', 'K26', 'K27', 'K28', 'K31', 'K35', 'K36', 'K37', 'K38', 'K40', 'K41', 'K42', 'K43', 'K45', 'K46', 'K50', 'K51', 'K52', 'K56', 'K58', 'K59', 'K60', 'K61', 'K62', 'K63', 'K65', 'K66', 'K70', 'K71', 'K72', 'K74', 'K75', 'K76', 'K80', 'K81', 'K82', 'K83', 'K90', 'K91', 'K92', 'K93',
        'L89',
        'M05', 'M06', 'M11', 'M12', 'M16', 'M17', 'M18', 'M19', 'M32', 'M35', 'M36', 'M41', 'M43', 'M45', 'M46', 'M47', 'M48', 'M49', 'M50', 'M51', 'M61', 'M62', 'M66', 'M80', 'M81', 'M83', 'M84', 'M86', 'M89', 'M92', 'M96',
        'N00', 'N03', 'N04', 'N05', 'N10', 'N11', 'N13', 'N15', 'N17', 'N18', 'N20', 'N21', 'N23', 'N25', 'N28', 'N29', 'N30', 'N31', 'N32', 'N34', 'N35', 'N36', 'N39', 'N40', 'N41', 'N42', 'N43', 'N44', 'N45', 'N47', 'N48', 'N49', 'N50', 'N51', 'N60', 'N61', 'N62', 'N63', 'N64', 'N73', 'N75', 'N76', 'N80', 'N81', 'N82', 'N83', 'N84', 'N85', 'N89', 'N91', 'N92', 'N93', 'N94', 'N95', 'N96', 'N97', 'N99',
        'O00', 'O01', 'O02', 'O03', 'O04', 'O05', 'O06', 'O10', 'O11', 'O12', 'O13', 'O14', 'O15', 'O20', 'O21', 'O23', 'O24', 'O25', 'O26', 'O28', 'O30', 'O31', 'O32', 'O33', 'O34', 'O35', 'O36', 'O40', 'O41', 'O42', 'O43', 'O44', 'O46', 'O47', 'O48', 'O60', 'O61', 'O62', 'O63', 'O64', 'O65', 'O66', 'O68', 'O69', 'O70', 'O72', 'O73', 'O75', 'O80', 'O82', 'O84', 'O86', 'O87', 'O88', 'O89', 'O90', 'O98', 'O99',
        'P00', 'P02', 'P03', 'P04', 'P07', 'P08', 'P12', 'P21', 'P22', 'P23', 'P24', 'P25', 'P27', 'P28', 'P36', 'P37', 'P39', 'P57', 'P59', 'P70', 'P78', 'P90', 'P92',
        'Q05', 'Q12', 'Q16', 'Q17', 'Q21', 'Q24', 'Q25', 'Q31', 'Q35', 'Q36', 'Q37', 'Q38', 'Q42', 'Q43', 'Q50', 'Q51', 'Q54', 'Q61', 'Q66', 'Q67', 'Q69', 'Q72', 'Q76', 'Q77', 'Q80', 'Q85', 'Q90', 'Q91', 'Q96',
        'R40', 'R57',
        'S00', 'S01', 'S02', 'S03', 'S05', 'S06', 'S07', 'S09', 'S10', 'S12', 'S14', 'S20', 'S22', 'S23', 'S24', 'S27', 'S29', 'S30', 'S31', 'S32', 'S33', 'S34', 'S37', 'S39', 'S41', 'S42', 'S43', 'S45', 'S51', 'S52', 'S53', 'S60', 'S61', 'S62', 'S63', 'S66', 'S68', 'S69', 'S71', 'S72', 'S73', 'S76', 'S80', 'S81', 'S82', 'S83', 'S86', 'S87', 'S88', 'S89', 'S90', 'S91', 'S92', 'S93', 'S95', 'S99',
        'T01', 'T02', 'T05', 'T10', 'T13', 'T14', 'T15', 'T16', 'T17', 'T18', 'T19', 'T20', 'T21', 'T24', 'T26', 'T28', 'T29', 'T30', 'T31', 'T36', 'T38', 'T54', 'T60', 'T61', 'T62', 'T63', 'T64', 'T65', 'T67', 'T70', 'T74', 'T74', 'T75', 'T78', 'T79', 'T81', 'T82', 'T83', 'T87', 'T88',
        'U88'
    ]
}

# =============================================================================
# HELPER UTILITIES
# =============================================================================

def log(msg, level="INFO"):
    symbols = {"INFO": "->", "OK": "[OK]", "WARN": "[!]", "RULE": "[*]", "DONE": "[V]"}
    try:
        print(f"  {symbols.get(level, '-')}{msg}")
    except RuntimeError:
        pass


def safe_to_datetime(series):
    return pd.to_datetime(series, errors="coerce")


def z_score_flag(df, group_cols, value_col, threshold=3.0):
    stats = (
        df.groupby(group_cols)[value_col]
        .agg(["mean", "std"])
        .reset_index()
    )
    stats["std"] = stats["std"].fillna(0)
    merged = df[group_cols + [value_col]].merge(stats, on=group_cols, how="left")
    z = np.where(
        merged["std"] > 0,
        (merged[value_col].fillna(0) - merged["mean"]) / merged["std"],
        0,
    )
    return pd.Series(z > threshold, index=df.index)


# =============================================================================
# HEURISTIC RULES
# =============================================================================

def run_heuristics(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()
    df["H_score"]   = 0.0
    df["H_reasons"] = ""

    cols = set(df.columns)

    def add_score(mask, score, label):
        df.loc[mask, "H_score"]   += score
        clean_label = label.replace('-', '_').replace(':', '_')
        feature_col = f"Feat_{clean_label}"
        df[feature_col] = mask.astype(int)
        df.loc[mask, "H_reasons"] += f"[{label}] "

    # H1 — Overlapping Length of Stay
    req = {"ID_Peserta", "Tgl_Masuk", "Tgl_Pulang", "Tingkat_Pelayanan", "ID_Kunjungan"}
    if req.issubset(cols):
        log("H1: Overlapping LOS", "RULE")
        inap_mask = df["Tingkat_Pelayanan"].astype(str).isin(cfg["TINGKAT_PELAYANAN_INAP"])
        df_s = df[inap_mask].sort_values(["ID_Peserta", "Tgl_Masuk"])
        df_s["_prev_pulang"] = df_s.groupby("ID_Peserta")["Tgl_Pulang"].shift(1)
        overlap = df_s["Tgl_Masuk"] < df_s["_prev_pulang"]
        overlap_ids = df_s.loc[overlap, "ID_Kunjungan"]
        add_score(df["ID_Kunjungan"].isin(overlap_ids), 0.90, "H1:Overlapping-LOS")
        df_s.drop(columns=["_prev_pulang"], inplace=True)
        log(f"  → {overlap.sum()} overlap ditemukan", "OK")
    else:
        log("H1 dilewati — kolom tidak lengkap", "WARN")

    # H2 — Phantom Billing
    log("H2: Phantom billing (kode kosong + tarif ada)", "RULE")
    phantom_pairs = [
        ("Kode_Prosedur_Khusus",   "Tarif_Prosedur_Khusus"),
        ("Kode_Protesis",          "Tarif_Protesis"),
        ("Kode_Pemeriksaan_Khusus","Tarif_Pemeriksaan_Khusus"),
        ("Kode_Obat_Khusus",       "Tarif_Obat_Khusus"),
    ]
    phantom_count = 0
    for kode_col, tarif_col in phantom_pairs:
        if kode_col in cols and tarif_col in cols:
            null_values = ["", "NONE", "NAN", "TDK_ADA_DATA", "0", "-", "N/A"]
            kode_kosong = (
                df[kode_col].isna()
                | df[kode_col].astype(str).str.upper().str.strip().isin(null_values)
            )
            tarif_ada = df[tarif_col].fillna(0) > 0
            mask = kode_kosong & tarif_ada
            phantom_count += mask.sum()
            add_score(mask, 0.75, f"H2:Phantom-{kode_col.replace('Kode_','')}")
    log(f"  → {phantom_count} phantom billing entries", "OK")

    # H3 — Komorbiditas tidak sinkron
    req = {"Kode_ICD10_Utama", "Kode_ICD10_Sekunder_1"}
    if req.issubset(cols):
        log("H3: Komorbiditas tidak sinkron", "RULE")
        ringan = cfg["ICD10_RINGAN"]
        berat  = cfg["ICD10_BERAT"]
        utama_ringan = df["Kode_ICD10_Utama"].astype(str).str[:3].isin(ringan)
        sek1_berat   = df["Kode_ICD10_Sekunder_1"].astype(str).str[:3].isin(berat)
        sek2_berat   = (
            df["Kode_ICD10_Sekunder_2"].astype(str).str[:3].isin(berat)
            if "Kode_ICD10_Sekunder_2" in cols else pd.Series(False, index=df.index)
        )
        mask = utama_ringan & (sek1_berat | sek2_berat)
        add_score(mask, 0.70, "H3:Komorbiditas-Mismatch")
        log(f"  → {mask.sum()} mismatch komorbiditas", "OK")

    # H4 — Kunjungan repetitif ekstrem
    req = {"ID_Peserta", "Poli_Tujuan", "Tgl_Masuk"}
    if req.issubset(cols):
        log("H4: Kunjungan repetitif ekstrem", "RULE")
        df["_bulan"] = df["Tgl_Masuk"].dt.to_period("M")
        df["_n_visit"] = df.groupby(["ID_Peserta", "Poli_Tujuan", "_bulan"])["ID_Kunjungan"].transform("count")
        df["_mean_visit"] = df.groupby("Poli_Tujuan")["_n_visit"].transform("mean")
        df["_std_visit"] = df.groupby("Poli_Tujuan")["_n_visit"].transform("std").fillna(0)
        df["_z_h4"] = np.where(df["_std_visit"] > 0, (df["_n_visit"] - df["_mean_visit"]) / df["_std_visit"], 0)

        mask = df["_z_h4"] > 3.0
        add_score(mask, 0.65, "H4:Kunjungan-Repetitif")

        df.rename(columns={
            "_n_visit": "Stat_Patient_Visits_Per_Month",
            "_mean_visit": "Stat_Mean_Visits_Poli",
            "_std_visit": "Stat_Std_Visits_Poli",
            "_z_h4": "Stat_Z_Score_Visits"
        }, inplace=True)
        df.drop(columns=["_bulan"], errors="ignore", inplace=True)
        gc.collect()
        log(f"  → {mask.sum()} repetitif ekstrem", "OK")

    # H5 — Severity tinggi + LOS sangat singkat + sembuh
    req = {"Tingkat_Keparahan", "Status_Pulang", "Lama_Dirawat"}
    if req.issubset(cols):
        log("H5: Upcoding severity (berat tapi 1 hari sembuh)", "RULE")
        mask = (
            (df["Tingkat_Keparahan"].astype(str) == "3")
            & (df["Status_Pulang"].astype(str).isin(cfg["STATUS_PULANG_SEMBUH"]))
            & (df["Lama_Dirawat"] <= 1)
        )
        add_score(mask, 0.75, "H5:Upcoding-Severity")
        log(f"  → {mask.sum()} upcoding severity", "OK")

    # H6 — Kunjungan simultan di lokasi berbeda
    req = {"ID_Peserta", "KabKota_RS", "Tgl_Masuk"}
    if req.issubset(cols):
        log("H6: Simultan di lokasi berbeda", "RULE")
        df["_n_kota"] = df.groupby(["ID_Peserta", "Tgl_Masuk"])["KabKota_RS"].transform("nunique")
        mask = df["_n_kota"] > 1
        add_score(mask, 0.90, "H6:Simultan-Beda-Kota")
        df.rename(columns={"_n_kota": "Stat_Unique_Cities_Same_Day"}, inplace=True)
        gc.collect()
        log(f"  → {mask.sum()} kunjungan simultan beda kota", "OK")

    # H7 — Top-up tanpa tindakan/diagnosis
    tarif_cols = [c for c in ["Tarif_Protesis", "Tarif_Obat_Khusus", "Tarif_Prosedur_Khusus", "Tarif_Pemeriksaan_Khusus"] if c in cols]
    if tarif_cols and "Tindakan_ICD9CM" in cols and "Kode_ICD10_Utama" in cols:
        log("H7: Top-up tanpa diagnosis/tindakan", "RULE")
        topup_ada = df[tarif_cols].fillna(0).sum(axis=1) > 0
        no_dx = (
            df["Tindakan_ICD9CM"].isna() | (df["Tindakan_ICD9CM"].astype(str).str.strip() == "")
        ) & (
            df["Kode_ICD10_Utama"].isna() | (df["Kode_ICD10_Utama"].astype(str).str.strip() == "")
        )
        mask = topup_ada & no_dx
        add_score(mask, 0.70, "H7:Topup-Tanpa-Dx")
        log(f"  → {mask.sum()} top-up tanpa diagnosis", "OK")

    # H8 — Lonjakan volume tindakan
    req = {"Tindakan_ICD9CM", "KabKota_RS", "Tipe_Kelas_RS", "Tgl_Masuk"}
    if req.issubset(cols):
        log("H8: Lonjakan volume tindakan", "RULE")
        tindakan_mask = df["Tindakan_ICD9CM"].notna() & (df["Tindakan_ICD9CM"].astype(str).str.strip() != "")
        df["_vol"] = 0
        if tindakan_mask.sum() > 0:
            df.loc[tindakan_mask, "_vol"] = df[tindakan_mask].groupby(["Tindakan_ICD9CM", "KabKota_RS", "Tipe_Kelas_RS", "Tgl_Masuk"])["ID_Kunjungan"].transform("count")
            df["_mean_vol"] = df.groupby(["Tindakan_ICD9CM", "KabKota_RS", "Tipe_Kelas_RS"])["_vol"].transform("mean")
            df["_std_vol"] = df.groupby(["Tindakan_ICD9CM", "KabKota_RS", "Tipe_Kelas_RS"])["_vol"].transform("std").fillna(0)
            df["_z_h8"] = np.where(df["_std_vol"] > 0, (df["_vol"] - df["_mean_vol"]) / df["_std_vol"], 0)

            mask = df["_z_h8"] > 3.0
            add_score(mask, 0.55, "H8:Lonjakan-Volume")

            df.rename(columns={
                "_vol": "Stat_Procedure_Volume",
                "_mean_vol": "Stat_Mean_Procedure_Volume",
                "_std_vol": "Stat_Std_Procedure_Volume",
                "_z_h8": "Stat_Z_Score_Procedure_Volume"
            }, inplace=True)
            gc.collect()
            log(f"  → {mask.sum()} lonjakan volume tindakan", "OK")

    # H9 — Top-up dominan
    topup_cols = [c for c in ["Tarif_Sub_Akut", "Tarif_Prosedur_Khusus", "Tarif_Protesis", "Tarif_Obat_Khusus", "Tarif_Pemeriksaan_Khusus"] if c in cols]
    if topup_cols and "Tarif_Dasar_INACBG" in cols:
        log("H9: Top-up > tarif dasar INACBG", "RULE")
        topup_sum  = df[topup_cols].fillna(0).sum(axis=1)
        tarif_dasar = df["Tarif_Dasar_INACBG"].fillna(0)
        mask = (tarif_dasar > 0) & (topup_sum > tarif_dasar)
        add_score(mask, 0.65, "H9:Topup-Dominan")
        log(f"  → {mask.sum()} klaim top-up > tarif dasar", "OK")

    # H10 — Severity tinggi tanpa pemeriksaan penunjang
    req = {"Tingkat_Keparahan", "Kode_Pemeriksaan_Khusus", "Tarif_Pemeriksaan_Khusus"}
    if req.issubset(cols):
        log("H10: Severity tinggi tanpa pemeriksaan penunjang", "RULE")
        is_berat = df["Tingkat_Keparahan"].astype(str) == "3"
        no_periksa = (
            df["Kode_Pemeriksaan_Khusus"].isna() | (df["Kode_Pemeriksaan_Khusus"].astype(str).str.strip() == "")
        ) & (df["Tarif_Pemeriksaan_Khusus"].fillna(0) == 0)
        mask = is_berat & no_periksa
        add_score(mask, 0.60, "H10:Severity-Tanpa-Periksa")
        log(f"  → {mask.sum()} severity tinggi tanpa pemeriksaan", "OK")

    # H11 — Outlier tarif vs peer group INACBG
    req = {"Klaim_Diajukan_RS", "KODE_INACBG", "Tipe_Kelas_RS", "Provinsi_RS"}
    if req.issubset(cols):
        log("H11: Outlier tarif vs peer group INACBG", "RULE")
        group_cols = ["KODE_INACBG", "Tipe_Kelas_RS", "Provinsi_RS"]
        df["_mean_tarif"] = df.groupby(group_cols)["Klaim_Diajukan_RS"].transform("mean")
        df["_std_tarif"] = df.groupby(group_cols)["Klaim_Diajukan_RS"].transform("std").fillna(0)
        df["_z_h11"] = np.where(df["_std_tarif"] > 0, (df["Klaim_Diajukan_RS"].fillna(0) - df["_mean_tarif"]) / df["_std_tarif"], 0)
        mask = df["_z_h11"] > 3.0
        add_score(mask, 0.55, "H11:Outlier-Tarif")

        df.rename(columns={
            "_mean_tarif": "Stat_Mean_Tarif_RS_Type",
            "_std_tarif": "Stat_Std_Tarif_RS_Type",
            "_z_h11": "Stat_Z_Score_Tarif_RS_Type"
        }, inplace=True)
        gc.collect()
        log(f"  → {mask.sum()} outlier tarif", "OK")

    # H12 — Heavy markup
    req = {"Klaim_Diajukan_RS", "Klaim_Disetujui_BPJS"}
    if req.issubset(cols):
        log("H12: Heavy markup klaim RS vs BPJS", "RULE")
        markup = df["Klaim_Diajukan_RS"] - df["Klaim_Disetujui_BPJS"]
        bpjs_nonzero = df["Klaim_Disetujui_BPJS"].fillna(0) > 0
        pct_markup = np.where(bpjs_nonzero, (markup / df["Klaim_Disetujui_BPJS"].replace(0, np.nan)) * 100, 0)
        mask = (markup > 5000) & (pct_markup > 20)
        add_score(mask, 0.65, "H12:Heavy-Markup")
        log(f"  → {mask.sum()} klaim heavy markup", "OK")

    return df


# =============================================================================
# ISOLATION FOREST
# =============================================================================

def run_localized_isolation_forest(df: pd.DataFrame, cfg: dict) -> pd.Series:
    features = ["Lama_Dirawat", "Klaim_Diajukan_RS", "Tarif_Dasar_INACBG", "Tarif_Sub_Akut"]
    df["IF_Anomaly_Score"] = 0.0

    for rs_class in df["Tipe_Kelas_RS"].unique():
        mask = df["Tipe_Kelas_RS"] == rs_class
        if mask.sum() < 100:
            continue

        X = df.loc[mask, features].fillna(df[features].median())
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(X)

        forest = IsolationForest(
            n_estimators=100,
            contamination=cfg["if_contamination"],
            random_state=42
        )
        raw_scores = forest.fit_predict(X_scaled)
        df.loc[mask, "IF_Anomaly_Score"] = np.where(raw_scores == -1, 1, 0)

    return df["IF_Anomaly_Score"]


# =============================================================================
# FINAL VERDICT ENGINE
# =============================================================================

def compute_final_label(df: pd.DataFrame, if_scores: pd.Series, cfg: dict) -> pd.DataFrame:
    weight_h   = 1 - cfg["if_score_weight"]
    weight_if = cfg["if_score_weight"]

    df["IF_Anomaly_Score"] = if_scores
    df["Final_Score"] = (df["H_score"] * weight_h) + (df["IF_Anomaly_Score"] * weight_if)

    HIGH = cfg["HIGH_CONFIDENCE_THRESHOLD"]
    MID  = cfg["MID_CONFIDENCE_THRESHOLD"]

    tier1 = df["Final_Score"] >= HIGH
    n_rules_triggered = df["H_reasons"].str.count(r"\[H\d+")
    tier2 = (df["Final_Score"] >= MID) & (n_rules_triggered >= 2)

    physically_impossible = (
        df["H_reasons"].str.contains("H1:Overlapping-LOS")
        | df["H_reasons"].str.contains("H6:Simultan-Beda-Kota")
    )

    df["label"] = np.where(tier1 | tier2 | physically_impossible, 1, 0)

    df["Fraud_Tier"] = "Aman"
    df.loc[tier2, "Fraud_Tier"] = "Mencurigakan (Tier 2)"
    df.loc[tier1, "Fraud_Tier"] = "Fraud Tinggi (Tier 1)"
    df.loc[physically_impossible & (df["label"] == 1), "Fraud_Tier"] = "Mustahil Klinis"

    df["H_reasons"] = df["H_reasons"].str.strip()
    df.loc[df["H_reasons"] == "", "H_reasons"] = "Tidak ada flag"

    return df


# =============================================================================
# BEHAVIORAL & SEQUENTIAL FEATURES
# =============================================================================

def add_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    log("Menambahkan behavioral & sequential features...", "RULE")

    if "ID_Peserta" in df.columns and "Tgl_Masuk" in df.columns:
        df = df.sort_values(["ID_Peserta", "Tgl_Masuk"])
        df["Stat_Days_Since_Last_Visit"] = df.groupby("ID_Peserta")["Tgl_Masuk"].diff().dt.days
        df["Stat_Rapid_Return"] = ((df["Stat_Days_Since_Last_Visit"] <= 3) & (df["Stat_Days_Since_Last_Visit"] >= 0)).astype(int)
    else:
        log("Behavioral feature 1 dilewati — kolom ID_Peserta atau Tgl_Masuk tidak ada", "WARN")

    if "Feat_H3_Komorbiditas_Mismatch" in df.columns:
        df["_rs_total_claims"] = df.groupby("KabKota_RS")["ID_Kunjungan"].transform("count")
        df["_rs_h3_flags"] = df.groupby("KabKota_RS")["Feat_H3_Komorbiditas_Mismatch"].transform("sum")
        df["Stat_RS_Upcoding_Rate"] = df["_rs_h3_flags"] / df["_rs_total_claims"]
        df.drop(columns=["_rs_total_claims", "_rs_h3_flags"], inplace=True)

    return df


# =============================================================================
# MAIN
# =============================================================================

def main():
    t_start = time.time()

    print()
    print("=" * 65)
    print("  BPJS FRAUD DETECTION — COMPREHENSIVE LABELING ENGINE")
    print("=" * 65)
    print()

    cfg = CONFIG

    # [1] Baca data secara lokal
    print("[1] Membaca dataset...")
    try:
        df = pd.read_parquet(cfg["input_file"], engine="pyarrow")
    except Exception as e:
        print(f"  ✗ Gagal membaca file lokasl: {e}")
        print(f"  Pastikan file '{cfg['input_file']}' berada di directory yang sama.")
        return

    log(f"Shape: {df.shape[0]:,} baris × {df.shape[1]} kolom", "OK")

    for col in ["Tgl_Masuk", "Tgl_Pulang"]:
        if col in df.columns:
            df[col] = safe_to_datetime(df[col])

    if "Lama_Dirawat" not in df.columns:
        if "Tgl_Masuk" in df.columns and "Tgl_Pulang" in df.columns:
            df["Lama_Dirawat"] = (df["Tgl_Pulang"] - df["Tgl_Masuk"]).dt.days + 1
            df["Lama_Dirawat"] = df["Lama_Dirawat"].clip(lower=1).fillna(1).astype(int)
            log("Lama_Dirawat dihitung dari Tgl_Masuk–Tgl_Pulang", "OK")

    for old_label in ["label", "Label_Fraud", "Is_Fraud"]:
        if old_label in df.columns:
            df.drop(columns=[old_label], inplace=True)
            log(f"Kolom '{old_label}' lama dihapus", "WARN")

    # [2] Heuristic rules
    print()
    print("[2] Menjalankan heuristic rules...")
    df = run_heuristics(df, cfg)
    df = add_behavioral_features(df)

    # [3] Isolation Forest
    print()
    print("[3] Menjalankan Isolation Forest...")
    if_scores = run_localized_isolation_forest(df, cfg)

    # [4] Final verdict
    print()
    print("[4] Menghitung label akhir...")
    df = compute_final_label(df, if_scores, cfg)

    # [5] Statistik Ringkas
    total = len(df)
    n_fraud = df["label"].sum()
    n_aman = total - n_fraud
    pct = n_fraud / total * 100

    tier_counts = df.loc[df["label"] == 1, "Fraud_Tier"].value_counts()

    print()
    print("=" * 65)
    print("  HASIL AKHIR")
    print("=" * 65)
    log(f"Total klaim          : {total:>12,}", "INFO")
    log(f"Label FRAUD          : {n_fraud:>12,}  ({pct:.2f}%)", "DONE")
    log(f"Label AMAN           : {n_aman:>12,}", "INFO")
    print()

    # [6] Simpan output lokal sederhana
    print()
    print("[6] Menyimpan output lokal...")

    # Buat file audit sampel (.csv)
    fraud_df = df[df["label"] == 1]
    safe_df  = df[df["label"] == 0].sample(n=min(500, len(df[df["label"] == 0])), random_state=42)
    audit_df = pd.concat([fraud_df, safe_df]).sample(frac=1, random_state=42)

    audit_cols = [
        "ID_Kunjungan", "ID_Peserta", "ID_Klaim_SEP",
        "Kode_ICD10_Utama", "KODE_INACBG", "Tingkat_Keparahan",
        "Status_Pulang", "Lama_Dirawat",
        "Klaim_Diajukan_RS", "Klaim_Disetujui_BPJS",
        "H_score", "IF_Anomaly_Score", "Final_Score",
        "Fraud_Tier", "H_reasons", "label"
    ]
    audit_cols = [c for c in audit_cols if c in audit_df.columns]
    audit_df[audit_cols].to_csv(cfg["audit_file"], index=False, encoding="utf-8-sig")
    log(f"Audit sample ({len(audit_df):,} baris) → {cfg['audit_file']}", "OK")

    # Bersihkan Target Leakage sebelum export Parquet utama
    feat_columns = [c for c in df.columns if str(c).startswith("Feat_")]
    stat_columns = [c for c in df.columns if str(c).startswith("Stat_")]

    leakage_columns = [
        "H_score", "Final_Score", "H_reasons", "Fraud_Tier",
        "IF_Anomaly_Score", "Klaim_Disetujui_BPJS"
    ] + feat_columns + stat_columns

    ml_ready_df = df.drop(columns=[c for c in leakage_columns if c in df.columns])

    # Export langsung ke parquet lokal
    ml_ready_df.to_parquet(cfg["output_file"], engine="pyarrow", compression="snappy", index=False)
    log(f"Dataset Parquet lengkap ({len(ml_ready_df):,} baris) → {cfg['output_file']}", "OK")

    elapsed = time.time() - t_start
    print()
    print(f"  Selesai dalam {elapsed:.1f} detik.")
    print("=" * 65)
    print()


if __name__ == "__main__":
    main()