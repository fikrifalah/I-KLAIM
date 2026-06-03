import os
import json
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler
from datetime import datetime

from src.database import init_db, get_stats, get_claims, get_claim_by_id, insert_claim
from src.inference import FraudInference

# Global model instance
inference_engine = None

class DashboardRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Suppress server logging for cleaner console output
        pass

    def send_json(self, data, status_code=200):
        """Sends a JSON response to the client."""
        self.send_response(status_code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()
        self.wfile.write(json.dumps(data).encode('utf-8'))

    def serve_static(self, file_path, content_type):
        """Serves a static file from disk."""
        if not os.path.exists(file_path):
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"File not found")
            return
            
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.end_headers()
        with open(file_path, 'rb') as f:
            self.wfile.write(f.read())

    def do_OPTIONS(self):
        """Handles CORS preflight requests."""
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

    def do_GET(self):
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        query_params = urllib.parse.parse_qs(parsed_url.query)

        # 1. Serve Frontend Root
        if path == "/" or path == "/index.html":
            self.serve_static("src/static/index.html", "text/html")
            return

        # 2. Serve Static Assets
        elif path.startswith("/static/"):
            filename = path.replace("/static/", "")
            file_path = os.path.join("src", "static", filename)
            
            # Map extensions to mime types
            if filename.endswith(".css"):
                content_type = "text/css"
            elif filename.endswith(".js"):
                content_type = "application/javascript"
            elif filename.endswith(".png"):
                content_type = "image/png"
            elif filename.endswith(".jpg") or filename.endswith(".jpeg"):
                content_type = "image/jpeg"
            else:
                content_type = "text/plain"
                
            self.serve_static(file_path, content_type)
            return

        # 3. GET /api/stats
        elif path == "/api/stats":
            try:
                stats = get_stats()
                self.send_json(stats)
            except Exception as e:
                self.send_json({"error": str(e)}, 500)
            return

        # 4. GET /api/claims
        elif path == "/api/claims":
            try:
                page = int(query_params.get('page', [1])[0])
                per_page = int(query_params.get('per_page', [10])[0])
                
                status_raw = query_params.get('status', [None])[0]
                status = int(status_raw) if status_raw is not None else None
                
                search = query_params.get('search', [None])[0]
                
                claims_data = get_claims(page=page, per_page=per_page, filter_status=status, search_query=search)
                self.send_json(claims_data)
            except Exception as e:
                self.send_json({"error": str(e)}, 500)
            return

        # 5. GET /api/claims/{id}
        elif path.startswith("/api/claims/"):
            try:
                claim_id = int(path.split("/")[-1])
                claim = get_claim_by_id(claim_id)
                if claim:
                    self.send_json(claim)
                else:
                    self.send_json({"error": "Claim not found"}, 404)
            except Exception as e:
                self.send_json({"error": str(e)}, 500)
            return

        # Path not matched
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path

        # POST /api/predict
        if path == "/api/predict":
            try:
                content_length = int(self.headers.get('Content-Length', 0))
                body = self.rfile.read(content_length).decode('utf-8')
                input_data = json.loads(body)
                
                record = input_data.get('record', {})
                if not record:
                    self.send_json({"error": "Record dictionary is required"}, 400)
                    return
                
                global inference_engine
                
                # Run prediction
                if inference_engine is None:
                    # Fallback prediction
                    import random
                    fraud_prob = random.uniform(0.01, 0.95)
                    predicted_label = 1 if fraud_prob >= 0.47 else 0
                    shap_reasons = [
                        {"rank": 1, "feature": "Tarif_Dasar_INACBG", "value_provided": record.get("Tarif_Dasar_INACBG", 0.0), "impact_score": 0.35},
                        {"rank": 2, "feature": "Lama_Dirawat", "value_provided": record.get("Lama_Dirawat", 1), "impact_score": 0.22},
                        {"rank": 3, "feature": "Poli_Tujuan", "value_provided": record.get("Poli_Tujuan", "Unknown"), "impact_score": 0.15}
                    ]
                else:
                    # Clean input record types
                    cleaned_record = {}
                    for k, v in record.items():
                        if v == "" or v is None:
                            cleaned_record[k] = None
                        elif k in ['Tarif_Dasar_INACBG', 'Tarif_Sub_Akut', 'Tarif_Protesis', 'Tarif_Obat_Khusus', 
                                   'Tarif_Prosedur_Khusus', 'Tarif_Pemeriksaan_Khusus', 'Bobot_Faktor', 'Spesifikasi_Kasus', 
                                   'Tingkat_Keparahan']:
                            try:
                                cleaned_record[k] = float(v)
                            except ValueError:
                                cleaned_record[k] = v
                        else:
                            cleaned_record[k] = v
                    
                    explanation = inference_engine.explain_record(cleaned_record)
                    fraud_prob = explanation['fraud_probability']
                    predicted_label = 1 if fraud_prob >= 0.47 else 0
                    shap_reasons = explanation['top_reasons']
                    
                # Save to database
                new_id = insert_claim(record, predicted_label, fraud_prob, shap_reasons)
                
                self.send_json({
                    "success": True,
                    "claim_id": new_id,
                    "predicted_label": predicted_label,
                    "fraud_probability": fraud_prob,
                    "top_reasons": shap_reasons
                })
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.send_json({"error": f"Prediction error: {str(e)}"}, 500)
            return

        self.send_response(404)
        self.end_headers()

def run_server(port=8000):
    # Initialize DB
    print("=== Initializing I-KLAIM Database ===")
    try:
        init_db()
    except Exception as e:
        print(f"[Error] Failed to initialize database: {e}")

    # Load ML Model
    global inference_engine
    print("=== Loading ML Model Pipeline ===")
    try:
        inference_engine = FraudInference()
    except Exception as e:
        print(f"[Warning] ML Model pipeline could not be loaded: {e}.")
        print("Predictions will run in fallback dummy mode.")

    server_address = ('', port)
    httpd = HTTPServer(server_address, DashboardRequestHandler)
    print(f"\n[SUCCESS] I-KLAIM Dashboard Server running on http://localhost:{port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        httpd.server_close()

if __name__ == "__main__":
    run_server()
