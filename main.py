import cv2
import threading
import queue
import time
import os
import uvicorn
from fastapi import FastAPI, BackgroundTasks, Response
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from src.detector import TrafficDetector
from src.speed_estimator import SpeedEstimator
from src.anpr import ANPR_Processor
from src.database import ViolationDB

# ⚡ ENTERPRISE FASTAPI INFERENCE SERVER ⚡
app = FastAPI(title="Campus Traffic Analytics Engine", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Global queues for Producer-Consumer architecture (High-Performance Multi-threading)
frame_queue = queue.Queue(maxsize=60)
result_queue = queue.Queue(maxsize=60)

# Settings
SPEED_LIMIT_KMPH = 40.0
VIDEO_STREAM_URL = r"data/12781265-hd_1920_1080_50fps.mp4"

class InferenceEngine:
    def __init__(self):
        self.detector = TrafficDetector(vehicle_model_path="models/yolov8x.pt", pt_model_path="runs/detect/campus_models/helmet_v1/weights/best.pt")
        self.speed_estimator = SpeedEstimator(fps=30)
        self.anpr = ANPR_Processor()
        self.db = ViolationDB("violations.db")
        self.logged_violations = set()
        os.makedirs("evidence", exist_ok=True)

    def process_frame(self, frame, frame_count):
        tracked_vehicles = self.detector.track_vehicles(frame)
        
        for v in tracked_vehicles:
            box = v['box']
            cls_name = v['class']
            track_id = v['track_id']
            
            x1, y1, x2, y2 = [int(v) for v in box]
            speed = self.speed_estimator.estimate_speed(track_id, box)
            
            # Rendering BBoxes
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 165, 0), 2)
            cv2.putText(frame, f"{cls_name} #{track_id}", (x1, y1 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)
            cv2.putText(frame, f"{speed:.1f} KM/H", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if speed <= SPEED_LIMIT_KMPH else (0, 0, 255), 2)

            violation_type = None
            if speed > SPEED_LIMIT_KMPH:
                violation_type = "Overspeeding"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            elif cls_name.lower() in ["no helmet", "no-helmet", "without_helmet"]:
                violation_type = "No Helmet"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

            # ANPR & Logging
            if violation_type and track_id not in self.logged_violations:
                print(f"🚨 [VIOLATION] Type: {violation_type} | ID: {track_id} | Speed: {speed:.1f} km/h")
                crop = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)]
                plate_text = self.anpr.extract_license_plate(crop)
                
                img_path = f"evidence/id{track_id}_fp{frame_count}.jpg"
                cv2.imwrite(img_path, frame)
                
                self.db.log_violation(violation_type, speed, cls_name, plate_text, img_path)
                self.logged_violations.add(track_id)
                
        return frame

engine = InferenceEngine()

def video_producer():
    """ Runs on Background Thread - Pulls frames from IP Camera / File """
    cap = cv2.VideoCapture(VIDEO_STREAM_URL)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # Loop video
            continue
        if not frame_queue.full():
            frame_queue.put(frame)
        else:
            time.sleep(0.01)

def inference_consumer():
    """ Runs on Background Thread - AI Processing """
    frame_count = 0
    while True:
        if not frame_queue.empty():
            frame = frame_queue.get()
            frame_count += 1
            start_t = time.time()
            processed = engine.process_frame(frame, frame_count)
            fps = 1.0 / (time.time() - start_t)
            
            cv2.putText(processed, f"Engine FPS: {fps:.1f}", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 1.0, (200, 255, 255), 2)
            
            if not result_queue.full():
                result_queue.put(processed)
        else:
            time.sleep(0.01)

@app.on_event("startup")
def startup_event():
    threading.Thread(target=video_producer, daemon=True).start()
    threading.Thread(target=inference_consumer, daemon=True).start()

def generate_mjpeg():
    """ Yields JPEG frames to front-end HTTP Clients """
    while True:
        if not result_queue.empty():
            frame = result_queue.get()
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        else:
            time.sleep(0.01)

@app.get("/video_feed")
def video_feed():
    return StreamingResponse(generate_mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/api/health")
def health():
    return {"status": "AI Engine Online", "version": "2.0"}

@app.get("/api/violations")
def get_violations(limit: int = 10):
    return engine.db.get_recent_violations(limit=limit)

if __name__ == "__main__":
    print("🚀 [STARTUP] Booting High-Tech FastAPI AI Pipeline (Port 8000)...")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
