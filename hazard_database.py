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
            from gps_receiver import get_current_location
            loc = get_current_location(max_age=60)
            if loc is not None:
                return loc.lat, loc.lon
        except Exception:
            pass
        return None, None
        
    def log_hazard(self, object_type, risk_score):
        """Logs a hazard to the database if it's highly dangerous and we have GPS"""
        if risk_score < 70:
            return # Only log severe hazards

        # Apply 100-point cap for storage/logging (UI display cap is applied in assistant.py)
        stored_score = min(100.0, risk_score)

        lat, lon = self.get_latest_gps()

        if lat is not None and lon is not None:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(
                'INSERT INTO hazards (timestamp, object_type, risk_score, lat, lon) VALUES (?, ?, ?, ?, ?)',
                (time.time(), object_type, stored_score, lat, lon)
            )
            conn.commit()
            conn.close()
            print(f"[Hazard DB] Logged {object_type} at {lat}, {lon} (Risk: {stored_score:.1f})")
            
    def get_all_hazards(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT object_type, lat, lon, risk_score FROM hazards')
        results = cursor.fetchall()
        conn.close()
        return results
