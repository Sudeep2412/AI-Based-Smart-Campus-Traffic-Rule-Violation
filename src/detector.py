import time
from ultralytics import YOLO

class TrafficDetector:
    def __init__(self, vehicle_model_path="models/yolov8x.pt", pt_model_path=None):
        self.vehicle_model = YOLO(vehicle_model_path) if vehicle_model_path else None
        self.special_model = YOLO(pt_model_path) if pt_model_path else None

    def track_vehicles(self, frame):
        tracked = []
        
        # Run base vehicle tracking
        if self.vehicle_model:
            results = self.vehicle_model.track(frame, persist=True, verbose=False)
            if results and len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                for i in range(len(boxes)):
                    b = [float(x) for x in boxes.xyxy[i].cpu().numpy()]
                    cls_id = int(boxes.cls[i].cpu().numpy())
                    cls_name = self.vehicle_model.names[cls_id]
                    
                    # Track ID can be None if tracking fails
                    track_id_tensor = boxes.id
                    track_id = int(track_id_tensor[i].cpu().numpy()) if track_id_tensor is not None else int(time.time() * 1000 % 10000)
                    
                    tracked.append({'box': b, 'class': cls_name, 'track_id': track_id})
                    
        # Run special violation tracking (like helmet detection)
        if self.special_model:
            results_sp = self.special_model.track(frame, persist=True, verbose=False)
            if results_sp and len(results_sp) > 0 and results_sp[0].boxes is not None:
                boxes_sp = results_sp[0].boxes
                for i in range(len(boxes_sp)):
                    b = [float(x) for x in boxes_sp.xyxy[i].cpu().numpy()]
                    cls_id = int(boxes_sp.cls[i].cpu().numpy())
                    cls_name = self.special_model.names[cls_id]
                    
                    track_id_tensor = boxes_sp.id
                    track_id = int(track_id_tensor[i].cpu().numpy()) if track_id_tensor is not None else int(time.time() * 1000 % 10000)
                    # Offset track IDs to prevent collisions with the primary model
                    track_id += 50000 
                    
                    tracked.append({'box': b, 'class': cls_name, 'track_id': track_id})
                    
        return tracked
