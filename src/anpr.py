import easyocr
import cv2

class ANPR_Processor:
    def __init__(self):
        self.reader = easyocr.Reader(['en'], gpu=True)

    def extract_license_plate(self, crop):
        if crop is None or crop.size == 0:
            return "UNKNOWN"
            
        try:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            results = self.reader.readtext(gray)
            if results and len(results) > 0:
                # Sort by confidence or size, usually first result is best
                return results[0][1]
        except Exception:
            pass
            
        return "UNKNOWN"
