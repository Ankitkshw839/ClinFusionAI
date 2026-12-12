"""
Lightweight synchronous HTTP server for ClinFusion AI.
Bypasses the Windows Uvicorn/ASGI memory mapping (Error 1455) issues by running synchronously in the main thread.
"""

import sys
import os
import json
import cgi
from http.server import HTTPServer, BaseHTTPRequestHandler
import mimetypes

sys.path.append(r"D:\ClinFusionAI")
from src.api.pipeline import ClinFusionBackendPipeline

# Global pipeline instance
print("\n" + "="*50)
print("Starting ClinFusion AI Simple Backend (Port 8000)")
print("="*50)
try:
    ai_pipeline = ClinFusionBackendPipeline()
except Exception as e:
    print(f"Failed to load AI pipeline: {e}")
    sys.exit(1)

class ClinFusionHandler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        self.send_response(200, "ok")
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'POST, GET, OPTIONS')
        self.send_header("Access-Control-Allow-Headers", "X-Requested-With, Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path.startswith('/static/'):
            # Serve static files for XAI images
            filename = os.path.basename(self.path)
            filepath = os.path.join(r"D:\ClinFusionAI\outputs\api_static", filename)
            
            if os.path.exists(filepath):
                self.send_response(200)
                mimetype, _ = mimetypes.guess_type(filepath)
                self.send_header('Content-type', mimetype or 'application/octet-stream')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                with open(filepath, 'rb') as f:
                    self.wfile.write(f.read())
            else:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"File not found")
        else:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"Endpoint not found")

    def do_POST(self):
        if self.path == '/analyze':
            # Parse multipart/form-data
            ctype, pdict = cgi.parse_header(self.headers.get('content-type'))
            pdict['boundary'] = bytes(pdict['boundary'], "utf-8")
            
            if ctype == 'multipart/form-data':
                fields = cgi.parse_multipart(self.rfile, pdict)
                image_data = fields.get('file')[0]
                
                # Save temporarily
                upload_dir = r"D:\ClinFusionAI\outputs\api_uploads"
                os.makedirs(upload_dir, exist_ok=True)
                temp_path = os.path.join(upload_dir, "temp_upload.png")
                
                with open(temp_path, "wb") as f:
                    f.write(image_data)
                    
                import time
                start_time = time.time()
                
                try:
                    # Run AI Pipeline
                    static_dir = r"D:\ClinFusionAI\outputs\api_static"
                    results = ai_pipeline.process_image(temp_path, save_dir=static_dir)
                    results['processing_time_sec'] = round(time.time() - start_time, 2)
                    
                    response_data = {"status": "success", "data": results}
                    status_code = 200
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    response_data = {"status": "error", "message": str(e)}
                    status_code = 500
                    
                self.send_response(status_code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps(response_data).encode('utf-8'))
            else:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"Must be multipart/form-data")

def run(server_class=HTTPServer, handler_class=ClinFusionHandler, port=8000):
    server_address = ('127.0.0.1', port)
    httpd = server_class(server_address, handler_class)
    print(f"\n[Ready] Serving API at http://127.0.0.1:{port}/")
    print("Waiting for frontend requests...")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    httpd.server_close()
    print("Server stopped.")

if __name__ == '__main__':
    run()
