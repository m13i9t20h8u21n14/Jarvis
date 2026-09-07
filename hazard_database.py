import sqlite3
import json
import os
import time

class HazardDatabase:
    def __init__(self, db_path="hazards.db"):
        self.db_path = db_path
        self._init_db()
        
    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS hazards (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL,
                object_type TEXT,
                risk_score REAL,
                lat REAL,
                lon REAL
            )
        ''')
        conn.commit()
        conn.close()
        
    def get_latest_gps(self):
        """Reads the latest GPS coordinate sent from the phone"""
        try:
            if os.path.exists("latest_gps.json"):
                with open("latest_gps.json", "r") as f:
                    data = json.load(f)
                    # Only return if it's recent (e.g. last 60 seconds)
                    if time.time() - data.get("timestamp", 0) < 60:
                        return data.get("lat"), data.get("lon")
        except Exception:
            pass
        return None, None
        
    def log_hazard(self, object_type, risk_score):
        """Logs a hazard to the database if it's highly dangerous and we have GPS"""
        if risk_score < 70: 
            return # Only log severe hazards
            
        lat, lon = self.get_latest_gps()
        
        if lat is not None and lon is not None:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(
                'INSERT INTO hazards (timestamp, object_type, risk_score, lat, lon) VALUES (?, ?, ?, ?, ?)',
                (time.time(), object_type, risk_score, lat, lon)
            )
            conn.commit()
            conn.close()
            print(f"[Hazard DB] Logged {object_type} at {lat}, {lon} (Risk: {risk_score:.1f})")
            
    def get_all_hazards(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT object_type, lat, lon, risk_score FROM hazards')
        results = cursor.fetchall()
        conn.close()
        return results
