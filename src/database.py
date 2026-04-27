import sqlite3

class ViolationDB:
    def __init__(self, db_path="violations.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS violations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    violation_type TEXT,
                    speed REAL,
                    vehicle_class TEXT,
                    plate_text TEXT,
                    img_path TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            conn.commit()

    def log_violation(self, violation_type, speed, cls_name, plate_text, img_path):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO violations (violation_type, speed, vehicle_class, plate_text, img_path)
                VALUES (?, ?, ?, ?, ?)
            ''', (violation_type, float(speed), str(cls_name), str(plate_text), str(img_path)))
            conn.commit()

    def get_recent_violations(self, limit=10):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT * FROM violations ORDER BY timestamp DESC LIMIT ?
            ''', (limit,))
            rows = cursor.fetchall()
            return [{"id": r[0], "violation_type": r[1], "speed": r[2], "vehicle_class": r[3], "plate_text": r[4], "img_path": r[5], "timestamp": r[6]} for r in rows]
