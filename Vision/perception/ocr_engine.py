import cv2
import numpy as np

class OCREngine:
    def __init__(self):
        import easyocr
        # Initialize EasyOCR (runs on CUDA automatically if available)
        self.reader = easyocr.Reader(['en'], gpu=True)
        
    def read_text(self, frame, low_light_score=0.0):
        # Preprocessing based on lighting
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if low_light_score > 0.5:
            # Enhance contrast for dim images
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            gray = clahe.apply(gray)
            
        # Run EasyOCR
        # Returns list of (bounding_box, text, confidence)
        results = self.reader.readtext(gray)
        
        valid_results = []
        for (bbox, text, prob) in results:
            if prob > 0.45: # Strict enough to drop pure hallucinations, loose enough for signs
                valid_results.append({
                    "bbox": bbox, # [[x1,y1], [x2,y1], [x2,y2], [x1,y2]]
                    "text": text,
                    "confidence": prob
                })
                
        # Group by y (lines) then x (columns) for natural reading order
        if not valid_results:
            return ""
            
        # Sort top-to-bottom
        valid_results.sort(key=lambda x: x["bbox"][0][1])
        
        # Simple heuristic: if y-coordinates are within 20 pixels, treat as same line, sort left-to-right
        lines = []
        current_line = [valid_results[0]]
        
        for i in range(1, len(valid_results)):
            prev = current_line[-1]
            curr = valid_results[i]
            # check vertical distance
            if abs(curr["bbox"][0][1] - prev["bbox"][0][1]) < 20:
                current_line.append(curr)
            else:
                # Sort line left-to-right
                current_line.sort(key=lambda x: x["bbox"][0][0])
                lines.append(current_line)
                current_line = [curr]
                
        if current_line:
            current_line.sort(key=lambda x: x["bbox"][0][0])
            lines.append(current_line)
            
        # Compile text
        final_text = []
        for line in lines:
            line_text = " ".join([item["text"] for item in line])
            final_text.append(line_text)
            
        return "\n".join(final_text)
