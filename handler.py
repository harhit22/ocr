import runpod
import numpy as np
import cv2
import re
from paddleocr import PaddleOCR

def handler(event):
    import base64
    api_type = event['input'].get('action', 'ocr')
    if api_type == 'hello':
        return {'message': 'Hello, world! This is a test endpoint.'}

    elif api_type == 'ocr':
        ocr = PaddleOCR(use_angle_cls=False, lang='en', use_gpu=False, det_db_box_thresh=0.5, rec_algorithm='CRNN', rec_image_shape='3, 32, 100', use_space_char=True, enable_mkldnn=False)
        image_b64 = event['input'].get('image')
        bbox = event['input'].get('bbox', None)
        if not image_b64:
            return {'error': 'No image provided'}
        file_bytes = np.frombuffer(base64.b64decode(image_b64), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is None:
            return {'error': 'Invalid image'}
        if bbox:
            x1, y1, x2, y2 = map(int, bbox)
            h, w = img.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            plate_img = img[y1:y2, x1:x2]
        else:
            plate_img = img
        if plate_img.size == 0:
            return {'error': 'Empty image after crop'}
        try:
            gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
            if gray.shape[0] < 50:
                gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            ocr_input = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            result = ocr.ocr(ocr_input)
            texts, confidences = [], []
            if isinstance(result[0], dict):
                texts = result[0].get('rec_texts', [])
                confidences = result[0].get('rec_scores', [])
            else:
                for line in result[0]:
                    if not line or len(line) < 2:
                        continue
                    text_data = line[1]
                    if isinstance(text_data, (list, tuple)) and len(text_data) >= 2:
                        texts.append(text_data[0])
                        confidences.append(text_data[1])
            full_text = " ".join(texts).upper()
            avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
            plate_pattern = r"\b[A-Z]{2}\s?\d{1,2}\s?[A-Z]{0,3}\s?\d{3,4}\b"
            matches = re.findall(plate_pattern, full_text)
            if matches:
                best_text = matches[0].replace(" ", "")
            else:
                best_text = re.sub(r'[^A-Z0-9]', '', full_text)
                if len(best_text) < 4:
                    best_text = ''
            return {
                'plate_number': best_text,
                'confidence': float(avg_conf),
                'raw_text': full_text,
                'message': f"Plate detected: {best_text}" if best_text else "No plate pattern found"
            }
        except Exception as e:
            return {'plate_number': '', 'confidence': 0.0, 'error': str(e)}
    else:
        return {'error': f'Unknown action: {api_type}'}

runpod.serverless.start({"handler": handler})
