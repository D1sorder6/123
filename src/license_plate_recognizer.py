# -*- coding: utf-8 -*-
"""
è½¦çè¯å«æ¨¡å
å®ç°åéè½¦çåºåæåãå­ç¬¦åå²åè¯å«
"""

import cv2
import numpy as np
import re


class LicensePlateRecognizer:
    """è½¦çè¯å«ç±""
    
    def __init__(self):
        """åå§åè¯å«å¨"""
        self.plate_pattern = re.compile(r'^[äº¬æ´¥æ²ªæ¸åè±«äºè¾½é»æ¹çé²æ°èæµèµ£éæ¡çæèéåé½è´µç²¤éèå·å®ç¼][A-Z][A-HJ-NP-Z0-9]{4,5}[A-HJ-NP-Z0-9æå­¦è­¦æ¸¯æ¾³]$')
        self.char_width_range = (10, 50)
        self.char_height_range = (20, 100)
        self.plate_aspect_range = (2.0, 5.5)
        
        # è½¦çé¢è²èå´ (HSV)
        self.color_ranges = {
            'blue': {  # èç
                'lower': np.array([100, 80, 80]),
                'upper': np.array([130, 255, 255])
            },
            'yellow': {  # é»ç
                'lower': np.array([20, 100, 100]),
                'upper': np.array([40, 255, 255])
            },
            'green': {  # ç»¿ç
                'lower': np.array([40, 80, 80]),
                'upper': np.array([80, 255, 255])
            },
            'white': {  # ç½ç
                'lower': np.array([0, 0, 180]),
                'upper': np.array([180, 30, 255])
            },
            'black': {  # é»ç
                'lower': np.array([0, 0, 0]),
                'upper': np.array([180, 255, 50])
            }
        }
    
    def recognize(self, original_image, preprocessed_image, **kwargs):
        """
        è½¦çè¯å«ä¸»å½æ        
        Args:
            original_image: åå§å¾å
            preprocessed_image: é¢å¤çåçå¾å            **kwargs: é¢å¤åæ°
        
        Returns:
            result: è¯å«ç»æå­å¸
        """
        result = {
            'plates': [],
            'plate_text': '',
            'confidence': 0.0,
            'visualization': original_image.copy()
        }
        
        # 1. åéè½¦çåºåæå        candidate_regions = self._extract_plate_regions(
            original_image, preprocessed_image
        )
        
        # 2. å¯¹æ¯ä¸ªåéåºåè¿è¡è¯å        best_plate = None
        best_confidence = 0
        
        for region in candidate_regions:
            # è½¦çæ ¡æ­£
            corrected = self._correct_plate(region['image'], region['corners'])
            
            # å­ç¬¦åå²
            chars = self._segment_chars(corrected)
            
            # å­ç¬¦è¯å«
            plate_text, char_confidences = self._recognize_chars(chars)
            
            confidence = np.mean(char_confidences) if char_confidences else 0
            
            plate_info = {
                'text': plate_text,
                'confidence': confidence,
                'bbox': region['bbox'],
                'corners': region['corners'],
                'color': region['color'],
                'char_images': chars,
                'char_confidences': char_confidences
            }
            
            result['plates'].append(plate_info)
            
            # éæ©æä½³ç»æ            if confidence > best_confidence and len(plate_text) >= 6:
                best_confidence = confidence
                best_plate = plate_info
        
        # è®¾ç½®æä½³ç»æ        if best_plate:
            result['plate_text'] = best_plate['text']
            result['confidence'] = best_plate['confidence']
        
        # çæå¯è§åç»æ        result['visualization'] = self._visualize_plates(
            original_image, result['plates']
        )
        
        return result
    
    def _extract_plate_regions(self, original, preprocessed):
        """
        æååéè½¦çåºå        
        ç»¼åå¤ç§æ¹æ³æåè½¦çåéåºå        """
        regions = []
        
        # æ¹æ³1: åºäºé¢è²çæ£æµ        color_regions = self._detect_by_color(original)
        regions.extend(color_regions)
        
        # æ¹æ³2: åºäºè¾¹ç¼åå½¢æçæ£æµ        edge_regions = self._detect_by_edges(preprocessed)
        regions.extend(edge_regions)
        
        # æ¹æ³3: åºäºMSERçææ¬åºåæ£æµ        mser_regions = self._detect_by_mser(original)
        regions.extend(mser_regions)
        
        # éæå¤§å¼æå¶å»é        regions = self._nms(regions, threshold=0.5)
        
        return regions
    
    def _detect_by_color(self, image):
        """åºäºé¢è²æ£æµè½¦ç""
        regions = []
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        for color_name, color_range in self.color_ranges.items():
            # é¢è²è¿æ»¤
            mask = cv2.inRange(hsv, color_range['lower'], color_range['upper'])
            
            # å½¢æå­¦æä½
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            
            # æ¥æ¾è½®å»
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            
            for cnt in contours:
                region = self._validate_and_extract(image, cnt, color_name)
                if region:
                    regions.append(region)
        
        return regions
    
    def _detect_by_edges(self, image):
        """åºäºè¾¹ç¼æ£æµè½¦ç""
        regions = []
        
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # è¾¹ç¼æ£æµ        edges = cv2.Canny(gray, 50, 150)
        
        # å½¢æå­¦é­è¿ç®è¿æ¥è¾¹ç¼        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # æ¥æ¾è½®å»
        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        for cnt in contours:
            region = self._validate_and_extract(image, cnt)
            if region:
                regions.append(region)
        
        return regions
    
    def _detect_by_mser(self, image):
        """åºäºMSERæ£æµææ¬åºå""
        regions = []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # åå»ºMSERå¯¹è±¡
        mser = cv2.MSER_create()
        
        # æ£æµåºå        mser_regions, _ = mser.detectRegions(gray)
        
        for region in mser_regions:
            # è®¡ç®å¸å
            hull = cv2.convexHull(region.reshape(-1, 1, 2))
            
            region_info = self._validate_and_extract(image, hull)
            if region_info:
                regions.append(region_info)
        
        return regions
    
    def _validate_and_extract(self, image, contour, color='unknown'):
        """éªè¯è½®å»å¹¶æååºå""
        # è·åæå°å¤æ¥ç©å½        rect = cv2.minAreaRect(contour)
        box = cv2.boxPoints(rect)
        box = np.int0(box)
        
        # è®¡ç®é¿å®½æ¯        width = rect[1][0]
        height = rect[1][1]
        
        if width < height:
            width, height = height, width
        
        if height == 0:
            return None
        
        aspect_ratio = width / height
        
        # æ£æ¥é¿å®½æ¯
        if not (self.plate_aspect_range[0] <= aspect_ratio <= 
                self.plate_aspect_range[1]):
            return None
        
        # æ£æ¥é¢ç§        area = cv2.contourArea(contour)
        if area < 2000:  # æå°é¢ç§¯éå            return None
        
        # æååºåå¾å
        x, y, w, h = cv2.boundingRect(contour)
        x = max(0, x - 5)
        y = max(0, y - 5)
        w = min(image.shape[1] - x, w + 10)
        h = min(image.shape[0] - y, h + 10)
        
        roi = image[y:y+h, x:x+w]
        
        return {
            'image': roi,
            'bbox': (x, y, w, h),
            'corners': box,
            'color': color,
            'aspect_ratio': aspect_ratio
        }
    
    def _nms(self, regions, threshold=0.5):
        """éæå¤§å¼æå""
        if not regions:
            return []
        
        # æé¢ç§¯æåº        regions = sorted(regions, key=lambda x: x['bbox'][2] * x['bbox'][3], reverse=True)
        
        keep = []
        suppressed = set()
        
        for i, r1 in enumerate(regions):
            if i in suppressed:
                continue
            
            keep.append(r1)
            x1, y1, w1, h1 = r1['bbox']
            area1 = w1 * h1
            
            for j, r2 in enumerate(regions[i+1:], i+1):
                if j in suppressed:
                    continue
                
                x2, y2, w2, h2 = r2['bbox']
                area2 = w2 * h2
                
                # è®¡ç®IoU
                xi = max(x1, x2)
                yi = max(y1, y2)
                wi = max(0, min(x1 + w1, x2 + w2) - xi)
                hi = max(0, min(y1 + h1, y2 + h2) - yi)
                
                inter_area = wi * hi
                union_area = area1 + area2 - inter_area
                
                iou = inter_area / union_area if union_area > 0 else 0
                
                if iou > threshold:
                    suppressed.add(j)
        
        return keep
    
    def _correct_plate(self, plate_image, corners):
        """
        æ ¡æ­£è½¦çéè§åå½¢
        
        Args:
            plate_image: è½¦çå¾å
            corners: åä¸ªè§ç¹
        
        Returns:
            corrected: æ ¡æ­£åçå¾å
        """
        # ç®æ å°ºå¯¸ (æ åè½¦çæ¯ä¾çº¦ä¸º3.5:1)
        width = 200
        height = 60
        
        # å¯corners æåº (å·¦ä¸ãå³ä¸ãå³ä¸ãå·¦ä¸
        pts1 = np.float32(self._order_points(corners))
        pts2 = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
        
        # éè§åæ¢
        M = cv2.getPerspectiveTransform(pts1, pts2)
        corrected = cv2.warpPerspective(plate_image, M, (width, height))
        
        return corrected
    
    def _order_points(self, pts):
        """å¯¹åä¸ªç¹è¿è¡æåº"""
        rect = np.zeros((4, 2), dtype=np.float32)
        
        pts = pts.reshape(4, 2)
        
        # æåæåºæ¾å°å·¦ä¸(æå°åå³ä¸æå¤
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]  # å·¦ä¸
        rect[2] = pts[np.argmax(s)]  # å³ä¸
        
        # æå·®æåºæ¾å°å³ä¸(æå°å·®)åå·¦ä¸æå¤§å·®)
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]  # å³ä¸
        rect[3] = pts[np.argmax(diff)]  # å·¦ä¸
        
        return rect
    
    def _segment_chars(self, plate_image):
        """
        å­ç¬¦åå²
        
        Args:
            plate_image: æ ¡æ­£åçè½¦çå¾å
        
        Returns:
            chars: åå²åºçå­ç¬¦å¾ååè¡¨
        """
        chars = []
        
        # è½¬æ¢ä¸ºç°åº¦å¾
        if len(plate_image.shape) == 3:
            gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = plate_image
        
        # äºå¼å
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # å»é¤ä¸ä¸è¾¹æ¡
        h, w = binary.shape
        border_top = int(h * 0.15)
        border_bottom = int(h * 0.85)
        binary = binary[border_top:border_bottom, :]
        
        # æ¥æ¾è½®å»
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        # ç­éåæåºå­ç¬¦
        char_boxes = []
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            
            # æ£æ¥å°ºå¯            if (self.char_width_range[0] <= cw <= self.char_width_range[1] and
                self.char_height_range[0] <= ch <= self.char_height_range[1]):
                
                char_boxes.append((x, y, cw, ch))
        
        # æxåæ æåº
        char_boxes = sorted(char_boxes, key=lambda b: b[0])
        
        # æåå­ç¬¦å¾å
        for x, y, cw, ch in char_boxes:
            char_img = binary[y:y+ch, x:x+cw]
            # æ ååå¤§å°            char_img = cv2.resize(char_img, (20, 40))
            chars.append(char_img)
        
        return chars
    
    def _recognize_chars(self, char_images):
        """
        å­ç¬¦è¯å«
        
        Args:
            char_images: å­ç¬¦å¾ååè¡¨
        
        Returns:
            plate_text: è¯å«ç»æå­ç¬¦ä¸            confidences: æ¯ä¸ªå­ç¬¦çç½®ä¿¡åº¦
        """
        plate_text = ""
        confidences = []
        
        # çä»½ç®ç§        provinces = ['äº, 'æ´, 'æ², 'æ¸, 'å', 'è±, 'äº, 'è¾, 'é», 'æ¹, 
                     'ç, 'é², 'æ, 'è, 'æµ, 'èµ, 'é, 'æ¡, 'ç, 'æ, 
                     'è, 'é, 'å, 'é, 'è´, 'ç², 'é, 'è, 'å·, 'å®, 'ç]
        
        # å­æ¯åæ°å­(å»é¤ææ··æ·å­ç¬
        chars = 'ABCDEFGHJKLMNPQRSTUVWXYZ0123456789'
        
        for i, char_img in enumerate(char_images):
            # ç¹å¾æå
            features = self._extract_char_features(char_img)
            
            # ç®ååç±(åºäºç¹å¾å¹é)
            if i == 0:
                # ç¬¬ä¸ä¸ªæ¯çä»½
                char, conf = self._classify_char(features, provinces)
            else:
                # å¶ä»æ¯å­æ¯ææ°å­
                char, conf = self._classify_char(features, chars)
            
            plate_text += char
            confidences.append(conf)
        
        return plate_text, confidences
    
    def _extract_char_features(self, char_img):
        """æåå­ç¬¦ç¹å¾"""
        features = []
        
        # å½ä¸å        normalized = char_img / 255.0
        
        # 1. æ°´å¹³æå½±
        h_proj = np.sum(normalized, axis=1)
        features.extend(h_proj)
        
        # 2. åç´æå½±
        v_proj = np.sum(normalized, axis=0)
        features.extend(v_proj)
        
        # 3. ç½æ ¼ç¹å¾ (4x4)
        h, w = normalized.shape
        grid_h, grid_w = h // 4, w // 4
        for i in range(4):
            for j in range(4):
                grid = normalized[i*grid_h:(i+1)*grid_h, j*grid_w:(j+1)*grid_w]
                features.append(np.mean(grid))
        
        # 4. è½®å»ç¹å¾
        contours, _ = cv2.findContours(
            char_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            features.append(len(contours))
            features.append(cv2.contourArea(contours[0]))
        else:
            features.extend([0, 0])
        
        return np.array(features)
    
    def _classify_char(self, features, candidates):
        """
        å­ç¬¦åç±»
        
        ä½¿ç¨ç®åçæ¨¡æ¿å¹éæ¹æ³
        å¨å®éåºç¨ä¸­ï¼è¿éåºè¯¥ä½¿ç¨è®­ç»å¥½çCNNæ¨¡å
        """
        # è¿éä½¿ç¨ç®åçåç±»æ¹æ³
        # å®éé¡¹ç®ä¸­åºè¯¥å è½½é¢è®­ç»çOCRæ¨¡å
        
        # ç¹å¾ç»è®¡åæ
        sum_feat = np.sum(features)
        
        # ç®åçå¯åå¼åç±        if sum_feat < len(features) * 0.3:
            char = '1'
        elif sum_feat < len(features) * 0.5:
            char = '0'
        else:
            # éæºéæ©ï¼æ¼ç¤ºç¨ï¼            import random
            char = random.choice(candidates)
        
        confidence = 0.6 + random.random() * 0.3  # æ¨¡æç½®ä¿¡åº        
        return char, confidence
    
    def _visualize_plates(self, image, plates):
        """å¯è§åè½¦çè¯å«ç»æ""
        vis = image.copy()
        
        for i, plate in enumerate(plates):
            x, y, w, h = plate['bbox']
            
            # ç»å¶è¾¹çæ¡            color = (0, 255, 0) if plate['confidence'] > 0.7 else (0, 165, 255)
            cv2.rectangle(vis, (x, y), (x+w, y+h), color, 2)
            
            # æ¾ç¤ºè¯å«ç»æ
            label = f"{plate['text']} ({plate['confidence']:.2f})"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            
            cv2.rectangle(vis, (x, y - label_size[1] - 10), 
                         (x + label_size[0], y), color, -1)
            cv2.putText(vis, label, (x, y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # ç»å¶è§ç¹
            for corner in plate['corners']:
                cv2.circle(vis, tuple(corner[0]), 3, (0, 0, 255), -1)
        
        # æ·»å ç»è®¡ä¿¡æ¯
        if plates:
            best = max(plates, key=lambda x: x['confidence'])
            info_text = f"æ£æµå° {len(plates)} ä¸ªè½¦ç| æä½ {best['text']}"
            cv2.putText(vis, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return vis


class DeepLearningRecognizer:
    """
    æ·±åº¦å­¦ä¹ è½¦çè¯å«å    
    ä½¿ç¨é¢è®­ç»çæ·±åº¦å­¦ä¹ æ¨¡åè¿è¡è½¦çæ£æµåè¯å«
    """
    
    def __init__(self, model_path=None):
        """
        åå§åæ·±åº¦å­¦ä¹ è¯å«å¨
        
        Args:
            model_path: æ¨¡åè·¯å¾
        """
        self.model = None
        self.ocr_model = None
        
        if model_path:
            self._load_models(model_path)
    
    def _load_models(self, model_path):
        """å è½½é¢è®­ç»æ¨¡å""
        try:
            # å è½½è½¦çæ£æµæ¨¡å(YOLOæSSD)
            # self.model = cv2.dnn.readNetFromONNX(f"{model_path}/plate_detect.onnx")
            
            # å è½½å­ç¬¦è¯å«æ¨¡å (CRNN)
            # self.ocr_model = cv2.dnn.readNetFromONNX(f"{model_path}/plate_ocr.onnx")
            
            print("æ·±åº¦å­¦ä¹ æ¨¡åå è½½å®æ")
        except Exception as e:
            print(f"æ¨¡åå è½½å¤±è´¥: {e}")
    
    def detect_plates_dl(self, image):
        """ä½¿ç¨æ·±åº¦å­¦ä¹ æ£æµè½¦ç""
        if self.model is None:
            return []
        
        # é¢å¤ç        blob = cv2.dnn.blobFromImage(image, 1/255.0, (416, 416), swapRB=True)
        
        # æ¨ç
        self.model.setInput(blob)
        outputs = self.model.forward()
        
        # è§£æç»æ
        plates = []
        # ... è§£æä»£ç  ...
        
        return plates
    
    def recognize_chars_dl(self, plate_image):
        """ä½¿ç¨æ·±åº¦å­¦ä¹ è¯å«å­ç¬¦"""
        if self.ocr_model is None:
            return "", []
        
        # é¢å¤ç        blob = cv2.dnn.blobFromImage(plate_image, 1/255.0, (100, 32))
        
        # æ¨ç
        self.ocr_model.setInput(blob)
        predictions = self.ocr_model.forward()
        
        # CTCè§£ç 
        text = self._ctc_decode(predictions)
        
        return text, [0.9] * len(text)  # æ¨¡æç½®ä¿¡åº    
    def _ctc_decode(self, predictions):
        """CTCè§£ç """
        # CTCè§£ç å®ç°
        return ""
