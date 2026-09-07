import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading
import time

class GPSHandler(BaseHTTPRequestHandler):
    def _set_response(self):
        self.send_response(200)
        self.send_header('Content-type', 'application/json')
        self.end_headers()

    def do_POST(self):
        content_length = int(self.headers['Content-Length']) 
        post_data = self.rfile.read(content_length)
        
        try:
            data = json.loads(post_data.decode('utf-8'))
            lat = data.get("lat")
            lon = data.get("lon")
            
            if lat is not None and lon is not None:
                with open("latest_gps.json", "w") as f:
                    json.dump({"lat": lat, "lon": lon, "timestamp": time.time()}, f)
                
                print(f"[GPS Receiver] Received: {lat}, {lon}")
                self._set_response()
                self.wfile.write(json.dumps({"status": "success"}).encode('utf-8'))
            else:
                self.send_response(400)
                self.end_headers()
        except Exception as e:
            print(f"[GPS Receiver Error]: {e}")
            self.send_response(500)
            self.end_headers()
            
    def log_message(self, format, *args):
        pass # Suppress default logging

def start_gps_server(port=8081):
    server_address = ('', port)
    httpd = HTTPServer(server_address, GPSHandler)
    print(f"[GPS Server] Starting on port {port}...")
    
    # Run in a background thread if called from assistant.py
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd

if __name__ == "__main__":
    # If run standalone
    server = start_gps_server()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.shutdown()
