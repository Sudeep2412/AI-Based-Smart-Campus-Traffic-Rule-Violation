import time

class SpeedEstimator:
    def __init__(self, fps=30):
        self.fps = fps
        self.history = {}

    def estimate_speed(self, track_id, box):
        # A simple dummy implementation to estimate speed from pixel displacement
        current_y = (box[1] + box[3]) / 2.0
        speed = 0.0
        now = time.time()
        
        if track_id in self.history:
            prev_y, prev_t, prev_speed = self.history[track_id][:3]
            dt = now - prev_t
            if dt > 0.05: # Update speed every 50ms at most
                # Rough scalar for pixel -> real world estimation
                pixel_speed = abs(current_y - prev_y) / dt
                speed = pixel_speed * 0.1
                # Save smoothed speed
                self.history[track_id] = (current_y, now, speed)
                return min(speed, 140.0)
            else:
                # Return previous speed
                if len(self.history[track_id]) == 3:
                    return self.history[track_id][2]
        
        # New track or no move
        self.history[track_id] = (current_y, now, speed)
        return speed
