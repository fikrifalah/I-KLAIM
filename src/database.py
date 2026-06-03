import os
import sqlite3
import json
import pandas as pd
from datetime import datetime

DB_PATH = 'data/klaim.db'

def get_connection():
    """Returns a connection to the SQLite database."""
    # Ensure directory exists
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes the database schema and seeds sample data if empty."""
    conn = get_connection()
    cursor = conn.cursor()
    
    # Create claims table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS claims (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        id_kunjungan TEXT UNIQUE,
        id_peserta TEXT,
        jenis_faskes_rs TEXT,
        poli_tujuan TEXT,
        tarif_dasar_inacbg REAL,
        lama_dirawat INTEGER,
        predicted_label INTEGER,
        fraud_probability REAL,
        raw_data TEXT,
        shap_explanations TEXT,
        created_at TEXT
    )
    """)
    conn.commit()
    
    # Check if empty to seed
    cursor.execute("SELECT COUNT(*) FROM claims")
    count = cursor.fetchone()[0]
    
    if count == 0:
        print("-> Database is empty. Seeding initial data...")
        seed_data(conn)
    else:
        print(f"-> Database already initialized with {count} records.")
        
    conn.close()

def seed_data(conn):
    """Seeds the database with sample claims from dataset_test.parquet."""
    test_file = 'data/processed/dataset_test.parquet'
    if not os.path.exists(test_file):
        print(f"  [Warning] Test file '{test_file}' not found. Seeding with manual dummy claims instead.")
        seed_dummies(conn)
        return
        
    try:
        from src.inference import FraudInference
        engine = FraudInference()
        
        # Load sample from test parquet
        df = pd.read_parquet(test_file)
        # Take 50 random samples
        sample_df = df.sample(n=min(50, len(df)), random_state=42)
        
        cursor = conn.cursor()
        seeded_count = 0
        
        for idx, (_, row) in enumerate(sample_df.iterrows()):
            record_dict = row.to_dict()
            
            # Generate unique ID_Kunjungan if missing
            id_kunj = record_dict.get('ID_Kunjungan')
            if not id_kunj or pd.isna(id_kunj) or id_kunj == 'nan':
                id_kunj = f"KUNJ-{20260000 + idx}"
                record_dict['ID_Kunjungan'] = id_kunj
                
            id_pes = record_dict.get('ID_Peserta')
            if not id_pes or pd.isna(id_pes) or id_pes == 'nan':
                id_pes = f"PES-{10000000 + idx}"
                record_dict['ID_Peserta'] = id_pes
                
            # Clean values for serialization
            cleaned_record = {}
            for k, v in record_dict.items():
                if pd.isna(v):
                    cleaned_record[k] = None
                elif isinstance(v, (pd.Timestamp, datetime)):
                    cleaned_record[k] = v.isoformat()
                else:
                    cleaned_record[k] = v
            
            # Predict and explain
            explanation = engine.explain_record(cleaned_record)
            
            cursor.execute("""
            INSERT OR IGNORE INTO claims (
                id_kunjungan, id_peserta, jenis_faskes_rs, poli_tujuan,
                tarif_dasar_inacbg, lama_dirawat, predicted_label, fraud_probability,
                raw_data, shap_explanations, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                str(id_kunj),
                str(id_pes),
                str(cleaned_record.get('Jenis_Faskes_RS', 'Rumah sakit')),
                str(cleaned_record.get('Poli_Tujuan', 'nan')),
                float(cleaned_record.get('Tarif_Dasar_INACBG', 0.0) or 0.0),
                int(cleaned_record.get('Lama_Dirawat', 1) or 1),
                1 if explanation['fraud_probability'] >= 0.47 else 0,
                float(explanation['fraud_probability']),
                json.dumps(cleaned_record),
                json.dumps(explanation['top_reasons']),
                datetime.now().isoformat()
            ))
            seeded_count += 1
            
        conn.commit()
        print(f"[OK] Seeded {seeded_count} records from Parquet successfully.")
        
    except Exception as e:
        print(f"  [Error] Failed to seed from parquet: {e}. Seeding dummies.")
        seed_dummies(conn)

def seed_dummies(conn):
    """Seeds database with dummy records as fallback."""
    cursor = conn.cursor()
    dummies = [
        {
            'ID_Kunjungan': 'KUNJ-20260001', 'ID_Peserta': 'PES-10000001',
            'Jenis_Faskes_RS': 'Rumah sakit', 'Poli_Tujuan': 'INT',
            'Tarif_Dasar_INACBG': 1205000.0, 'Lama_Dirawat': 5,
            'predicted_label': 1, 'fraud_probability': 0.825,
            'raw_data': json.dumps({'Bobot_Faktor': 78.5, 'Tgl_Masuk': '2026-06-01', 'Tgl_Pulang': '2026-06-06'}),
            'shap_explanations': json.dumps([
                {'rank': 1, 'feature': 'Tarif_Dasar_INACBG', 'value_provided': 1205000.0, 'impact_score': 0.45},
                {'rank': 2, 'feature': 'Lama_Dirawat', 'value_provided': 5, 'impact_score': 0.28},
                {'rank': 3, 'feature': 'Poli_Tujuan', 'value_provided': 'INT', 'impact_score': 0.12}
            ])
        },
        {
            'ID_Kunjungan': 'KUNJ-20260002', 'ID_Peserta': 'PES-10000002',
            'Jenis_Faskes_RS': 'Rumah sakit', 'Poli_Tujuan': 'OBG',
            'Tarif_Dasar_INACBG': 450000.0, 'Lama_Dirawat': 1,
            'predicted_label': 0, 'fraud_probability': 0.054,
            'raw_data': json.dumps({'Bobot_Faktor': 22.1, 'Tgl_Masuk': '2026-06-02', 'Tgl_Pulang': '2026-06-03'}),
            'shap_explanations': json.dumps([
                {'rank': 1, 'feature': 'Lama_Dirawat', 'value_provided': 1, 'impact_score': -0.15},
                {'rank': 2, 'feature': 'Tarif_Dasar_INACBG', 'value_provided': 450000.0, 'impact_score': -0.08}
            ])
        }
    ]
    
    for dummy in dummies:
        cursor.execute("""
        INSERT OR IGNORE INTO claims (
            id_kunjungan, id_peserta, jenis_faskes_rs, poli_tujuan,
            tarif_dasar_inacbg, lama_dirawat, predicted_label, fraud_probability,
            raw_data, shap_explanations, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            dummy['ID_Kunjungan'], dummy['ID_Peserta'], dummy['Jenis_Faskes_RS'], dummy['Poli_Tujuan'],
            dummy['Tarif_Dasar_INACBG'], dummy['Lama_Dirawat'], dummy['predicted_label'], dummy['fraud_probability'],
            dummy['raw_data'], dummy['shap_explanations'], datetime.now().isoformat()
        ))
        
    conn.commit()
    print("[OK] Seeded fallback dummy records successfully.")

def get_stats():
    """Calculates summary stats for the dashboard."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("SELECT COUNT(*) FROM claims")
    total_claims = cursor.fetchone()[0] or 0
    
    cursor.execute("SELECT COUNT(*) FROM claims WHERE predicted_label = 1")
    total_fraud = cursor.fetchone()[0] or 0
    
    cursor.execute("SELECT AVG(fraud_probability) FROM claims")
    avg_proba = cursor.fetchone()[0] or 0.0
    
    cursor.execute("SELECT AVG(lama_dirawat) FROM claims")
    avg_los = cursor.fetchone()[0] or 0.0
    
    conn.close()
    
    return {
        "total_claims": total_claims,
        "total_fraud": total_fraud,
        "fraud_rate": (total_fraud / total_claims) if total_claims > 0 else 0.0,
        "avg_probability": avg_proba,
        "avg_length_of_stay": avg_los
    }

def get_claims(page=1, per_page=10, filter_status=None, search_query=None):
    """Retrieves paginated, filtered, and searched claims from database."""
    conn = get_connection()
    cursor = conn.cursor()
    
    query = "SELECT * FROM claims WHERE 1=1"
    params = []
    
    if filter_status is not None:
        query += " AND predicted_label = ?"
        params.append(int(filter_status))
        
    if search_query:
        query += " AND (id_kunjungan LIKE ? OR id_peserta LIKE ? OR poli_tujuan LIKE ? OR jenis_faskes_rs LIKE ?)"
        term = f"%{search_query}%"
        params.extend([term, term, term, term])
        
    # Get total count for pagination
    cursor.execute(f"SELECT COUNT(*) FROM ({query})", params)
    total_count = cursor.fetchone()[0] or 0
    
    # Add sort and limit
    query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
    params.extend([per_page, (page - 1) * per_page])
    
    cursor.execute(query, params)
    rows = cursor.fetchall()
    
    claims = []
    for r in rows:
        claim_dict = dict(r)
        claim_dict['raw_data'] = json.loads(claim_dict['raw_data']) if claim_dict['raw_data'] else {}
        claim_dict['shap_explanations'] = json.loads(claim_dict['shap_explanations']) if claim_dict['shap_explanations'] else []
        claims.append(claim_dict)
        
    conn.close()
    
    return {
        "claims": claims,
        "total_count": total_count,
        "page": page,
        "per_page": per_page,
        "total_pages": (total_count + per_page - 1) // per_page
    }

def get_claim_by_id(claim_id):
    """Retrieves a single claim by its primary key ID."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM claims WHERE id = ?", (claim_id,))
    row = cursor.fetchone()
    conn.close()
    
    if row:
        claim_dict = dict(row)
        claim_dict['raw_data'] = json.loads(claim_dict['raw_data']) if claim_dict['raw_data'] else {}
        claim_dict['shap_explanations'] = json.loads(claim_dict['shap_explanations']) if claim_dict['shap_explanations'] else []
        return claim_dict
    return None

def insert_claim(raw_record, predicted_label, fraud_probability, shap_reasons):
    """Inserts a new claim prediction record into database."""
    conn = get_connection()
    cursor = conn.cursor()
    
    id_kunj = raw_record.get('ID_Kunjungan') or f"KUNJ-{int(datetime.now().timestamp())}"
    id_pes = raw_record.get('ID_Peserta') or f"PES-{int(datetime.now().timestamp() * 10) % 100000000}"
    raw_record['ID_Kunjungan'] = id_kunj
    raw_record['ID_Peserta'] = id_pes
    
    cursor.execute("""
    INSERT INTO claims (
        id_kunjungan, id_peserta, jenis_faskes_rs, poli_tujuan,
        tarif_dasar_inacbg, lama_dirawat, predicted_label, fraud_probability,
        raw_data, shap_explanations, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        str(id_kunj),
        str(id_pes),
        str(raw_record.get('Jenis_Faskes_RS', 'Rumah sakit')),
        str(raw_record.get('Poli_Tujuan', 'nan')),
        float(raw_record.get('Tarif_Dasar_INACBG', 0.0) or 0.0),
        int(raw_record.get('Lama_Dirawat', 1) or 1),
        int(predicted_label),
        float(fraud_probability),
        json.dumps(raw_record),
        json.dumps(shap_reasons),
        datetime.now().isoformat()
    ))
    conn.commit()
    new_id = cursor.lastrowid
    conn.close()
    return new_id
