# -*- coding: utf-8 -*-
"""
åè½¦ä½æ£æµæ¨¡åå®ç°åè½¦ä½åºååæãå ç¨å¤æ­ãå¤å¸§èåç­åè½
"""

import cv2
import numpy as np
from scipy import stats
from collections import deque


class ParkingSpaceDetector:
    """åè½¦ä½æ£æµç±»"""
    
    def __init__(self):
        """åå§åæ£æµå¨"""
        self.parking_spaces = []  # åè½¦ä½åè¡        self.history = deque(maxlen=10)  # åå²è®°å½ç¨äºå¤å¸§èå
        self.detection_params = {
            'min_area': 5000,
            'max_area': 50000,
            'aspect_ratio_range': (1.5, 4.0),
            'confidence_threshold': 0.6
        }
    
    def detect(self, original_image, preprocessed_image, 
               auto_detect_spaces=True, **kwargs):
        """
        æ£æµåè½¦ä½
        
        Args:
            original_image: åå§å¾å
            preprocessed_image: é¢å¤çåçå¾å            auto_detect_spaces: æ¯å¦èªå¨æ£æµåè½¦ä½åºå
            **kwargs: é¢å¤åæ°
        
        Returns:
            result: æ£æµç»æå­å        """
        result = {
            'spaces': [],
            'occupied_count': 0,
            'empty_count': 0,
            'confidence_scores': [],
            'visualization': original_image.copy()
        }
        
        # èªå¨æ£æµææå¨æ æ³¨åè½¦ä½        if auto_detect_spaces or not self.parking_spaces:
            self.parking_spaces = self._detect_parking_spaces(
                preprocessed_image, **kwargs
            )
        
        # å¦ææ²¡ææ£æµå°åè½¦ä½ï¼ä½¿ç¨é»è®¤åºå
        if not self.parking_spaces:
            self.parking_spaces = self._get_default_spaces(original_image.shape)
        
        # åææ¯ä¸ªåè½¦ä½        for space_id, space in enumerate(self.parking_spaces):
            space_info = self._analyze_space(
                original_image, preprocessed_image, space, space_id
            )
            result['spaces'].append(space_info)
            
            if space_info['occupied']:
                result['occupied_count'] += 1
            else:
                result['empty_count'] += 1
            
            result['confidence_scores'].append(space_info['confidence'])
        
        # çæå¯è§åç»æ        result['visualization'] = self._visualize_spaces(
            original_image, result['spaces']
        )
        
        # æ·»å å°åå²è®°å½        self.history.append(result['spaces'])
        
        return result
    
    def _detect_parking_spaces(self, image, **kwargs):
        """
        èªå¨æ£æµåè½¦ä½åºå
        
        ä½¿ç¨è¾¹ç¼æ£æµãéå¤«åæ¢åå½¢æå­¦æä½è¯å«åè½¦ä½çº¿æ        """
        spaces = []
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # è¾¹ç¼æ£æµ        edges = cv2.Canny(gray, 50, 150)
        
        # å½¢æå­¦é­è¿ç®è¿æ¥çº¿æ        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # éå¤«ç´çº¿æ£æµ        lines = cv2.HoughLinesP(
            edges, 1, np.pi/180, 
            threshold=50, 
            minLineLength=50, 
            maxLineGap=30
        )
        
        if lines is not None:
            # æåæ°´å¹³çº¿ååç´çº            horizontal_lines = []
            vertical_lines = []
            
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
                
                if angle < 20 or angle > 160:  # æ°´å¹³çº                    horizontal_lines.append(line[0])
                elif 70 < angle < 110:  # åç´çº                    vertical_lines.append(line[0])
            
            # åºäºçº¿æ¡äº¤ç¹æ¨æ­åè½¦ä½            spaces = self._infer_spaces_from_lines(
                horizontal_lines, vertical_lines, image.shape
            )
        
        # å¦æéå¤«åæ¢æªæ£æµå°è¶³å¤çº¿æ¡ï¼ä½¿ç¨è½®å»æ£æµ        if len(spaces) < 2:
            spaces = self._detect_spaces_by_contours(image, **kwargs)
        
        return spaces
    
    def _infer_spaces_from_lines(self, h_lines, v_lines, shape):
        """ä»çº¿æ¡æ¨æ­åè½¦ä½åºå"""
        spaces = []
        
        # ç®åï¼æ ¹æ®åç´çº¿åååºå        if len(v_lines) >= 2:
            # æxåæ æåº
            v_lines_sorted = sorted(v_lines, key=lambda l: (l[0] + l[2]) / 2)
            
            # æåxåæ 
            x_coords = []
            for line in v_lines_sorted:
                x = int((line[0] + line[2]) / 2)
                if not x_coords or abs(x - x_coords[-1]) > 50:
                    x_coords.append(x)
            
            # åå»ºåè½¦ä½åºå            h, w = shape[:2]
            y_top = int(h * 0.2)
            y_bottom = int(h * 0.8)
            
            for i in range(len(x_coords) - 1):
                x1 = x_coords[i]
                x2 = x_coords[i + 1]
                
                # æ£æ¥åºåå¤§å°æ¯å¦åç                width = x2 - x1
                height = y_bottom - y_top
                aspect_ratio = width / height if height > 0 else 0
                
                if (self.detection_params['aspect_ratio_range'][0] <= aspect_ratio <= 
                    self.detection_params['aspect_ratio_range'][1]):
                    spaces.append({
                        'id': i,
                        'bbox': (x1, y_top, x2, y_bottom),
                        'polygon': np.array([
                            [x1, y_top], [x2, y_top], 
                            [x2, y_bottom], [x1, y_bottom]
                        ])
                    })
        
        return spaces
    
    def _detect_spaces_by_contours(self, image, **kwargs):
        """éè¿è½®å»æ£æµåè½¦ä½"""
        spaces = []
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # äºå¼å
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # å½¢æå­¦æä½
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        # æ¥æ¾è½®å»
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        h, w = image.shape[:2]
        space_id = 0
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            
            # è¿æ»¤å°è½®å»åå¤§è½®å»            if not (self.detection_params['min_area'] <= area <= 
                   self.detection_params['max_area']):
                continue
            
            # è·åè¾¹çæ¡            x, y, cw, ch = cv2.boundingRect(cnt)
            aspect_ratio = cw / ch
            
            # æ£æ¥é¿å®½æ¯æ¯å¦ç¬¦ååè½¦ä½ç¹å¾            if (self.detection_params['aspect_ratio_range'][0] <= aspect_ratio <= 
                self.detection_params['aspect_ratio_range'][1]):
                
                spaces.append({
                    'id': space_id,
                    'bbox': (x, y, x + cw, y + ch),
                    'polygon': cnt.reshape(-1, 2),
                    'area': area
                })
                space_id += 1
        
        return spaces
    
    def _get_default_spaces(self, shape):
        """çæé»è®¤åè½¦ä½åºåï¼å½èªå¨æ£æµå¤±è´¥æ¶ï¼""
        spaces = []
        h, w = shape[:2]
        
        # æ¨¡æ3ä¸ªåè½¦ä½
        space_width = w // 4
        start_x = w // 8
        y_top = int(h * 0.25)
        y_bottom = int(h * 0.75)
        
        for i in range(3):
            x1 = start_x + i * space_width
            x2 = x1 + space_width - 20
            
            spaces.append({
                'id': i,
                'bbox': (x1, y_top, x2, y_bottom),
                'polygon': np.array([
                    [x1, y_top], [x2, y_top], 
                    [x2, y_bottom], [x1, y_bottom]
                ])
            })
        
        return spaces
    
    def _analyze_space(self, original, preprocessed, space, space_id):
        """
        åæåä¸ªåè½¦ä½ç¶æ        
        Args:
            original: åå§å¾å
            preprocessed: é¢å¤çåçå¾å            space: åè½¦ä½ä¿¡æ            space_id: åè½¦ä½ID
        
        Returns:
            space_info: åè½¦ä½ç¶æä¿¡æ        """
        x1, y1, x2, y2 = space['bbox']
        
        # ç¡®ä¿åæ å¨å¾åèå´å
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(original.shape[1], x2), min(original.shape[0], y2)
        
        # æååè½¦ä½åºå        roi_orig = original[y1:y2, x1:x2]
        roi_pre = preprocessed[y1:y2, x1:x2] if len(preprocessed.shape) == 2 else \
                   cv2.cvtColor(preprocessed[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        
        # è®¡ç®å¤ç§ç¹å¾
        features = self._extract_features(roi_orig, roi_pre)
        
        # åºäºç¹å¾å¤æ­å ç¨ç¶æ        occupied, confidence = self._classify_space(features)
        
        space_info = {
            'id': space_id,
            'bbox': (x1, y1, x2, y2),
            'occupied': occupied,
            'confidence': confidence,
            'features': features
        }
        
        return space_info
    
    def _extract_features(self, roi_orig, roi_pre):
        """æååè½¦ä½ç¹å¾""
        features = {}
        
        # 1. è¾¹ç¼å¯åº¦
        edges = cv2.Canny(roi_pre, 50, 150)
        features['edge_density'] = np.sum(edges > 0) / (roi_pre.shape[0] * roi_pre.shape[1])
        
        # 2. çº¹çå¤æåº¦ï¼ä½¿ç¨æ åå·®ï¼
        features['texture_complexity'] = np.std(roi_pre)
        
        # 3. é¢è²åå
        if len(roi_orig.shape) == 3:
            hsv = cv2.cvtColor(roi_orig, cv2.COLOR_BGR2HSV)
            features['color_variance'] = np.var(hsv[:, :, 1])  # é¥±ååº¦æ¹å·        else:
            features['color_variance'] = 0
        
        # 4. è½¦è¾æ£æµç¹å¾ï¼å©ç¨Haarç¹å¾æç®ååç±»å¨ï¼        features['vehicle_score'] = self._compute_vehicle_score(roi_pre)
        
        # 5. èæ¯å·®å¼
        features['intensity_mean'] = np.mean(roi_pre)
        
        return features
    
    def _compute_vehicle_score(self, roi):
        """è®¡ç®è½¦è¾å­å¨çå¯è½æ§åæ""
        # ä½¿ç¨ç®åçå¯åå¼æ¹æ³        # è½¦è¾éå¸¸å·æææ¾çæ°´å¹³ååç´è¾¹ç¼
        
        sobelx = cv2.Sobel(roi, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(roi, cv2.CV_64F, 0, 1, ksize=3)
        
        horizontal_strength = np.mean(np.abs(sobelx))
        vertical_strength = np.mean(np.abs(sobely))
        
        # è½¦è¾éå¸¸æå¼ºççæ°´å¹³ååç´è¾¹ç¼        score = (horizontal_strength + vertical_strength) / 255.0
        return min(score * 2, 1.0)  # å½ä¸åå°0-1
    
    def _classify_space(self, features):
        """
        åºäºç¹å¾åç±»åè½¦ä½ç¶æ        
        Returns:
            occupied: æ¯å¦è¢«å ç            confidence: ç½®ä¿¡åº        """
        # ç®åçè§ååç±»å        score = 0
        
        # è¾¹ç¼å¯åº¦é«éå¸¸è¡¨ç¤ºæè½¦è¾        if features['edge_density'] > 0.05:
            score += 0.3
        
        # çº¹çå¤æåº¦é«éå¸¸è¡¨ç¤ºæè½¦è¾        if features['texture_complexity'] > 30:
            score += 0.2
        
        # è½¦è¾åæ°
        score += features['vehicle_score'] * 0.4
        
        # é¢è²åå
        if features['color_variance'] > 500:
            score += 0.1
        
        occupied = score > self.detection_params['confidence_threshold']
        confidence = min(score, 1.0) if occupied else min(1.0 - score, 1.0)
        
        return occupied, confidence
    
    def _visualize_spaces(self, image, spaces):
        """å¯è§ååè½¦ä½ç¶æ""
        vis = image.copy()
        
        for space in spaces:
            x1, y1, x2, y2 = space['bbox']
            
            # æ ¹æ®ç¶æéæ©é¢è²
            if space['occupied']:
                color = (0, 0, 255)  # çº¢è² - å ç¨
                status = "å ç¨"
            else:
                color = (0, 255, 0)  # ç»¿è² - ç©ºé²
                status = "ç©ºé²"
            
            # ç»å¶è¾¹ç
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            
            # æ¾ç¤ºIDåç¶æ            label = f"ID:{space['id']} {status}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            
            cv2.rectangle(vis, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), color, -1)
            cv2.putText(vis, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # æ·»å ç»è®¡ä¿¡æ¯
        occupied_count = sum(1 for s in spaces if s['occupied'])
        empty_count = len(spaces) - occupied_count
        
        stats_text = f"æ»è®¡: {len(spaces)} | å ç¨: {occupied_count} | ç©ºé²: {empty_count}"
        cv2.putText(vis, stats_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        return vis
    
    def multi_frame_fusion(self, frame_buffer, results_buffer):
        """
        å¤å¸§èåæé«æ£æµç¨³å®æ        
        Args:
            frame_buffer: å¸§ç¼å²åº
            results_buffer: ç»æç¼å²å        
        Returns:
            fused_result: èååçç»æ
        """
        if len(results_buffer) < 2:
            return results_buffer[-1] if results_buffer else None
        
        # è·åææ°çåè½¦ä½éç½        latest_spaces = results_buffer[-1]['spaces']
        num_spaces = len(latest_spaces)
        
        # å¯¹æ¯ä¸ªåè½¦ä½è¿è¡æ¶é´èå
        fused_spaces = []
        
        for space_id in range(num_spaces):
            votes = []
            confidences = []
            
            for result in results_buffer:
                if space_id < len(result['spaces']):
                    space = result['spaces'][space_id]
                    votes.append(1 if space['occupied'] else 0)
                    confidences.append(space['confidence'])
            
            # å¤æ°æç¥¨
            avg_vote = np.mean(votes) if votes else 0
            avg_confidence = np.mean(confidences) if confidences else 0
            
            # èåå³ç­
            occupied = avg_vote > 0.5
            
            space_info = latest_spaces[space_id].copy()
            space_info['occupied'] = occupied
            space_info['confidence'] = avg_confidence
            space_info['fused'] = True
            
            fused_spaces.append(space_info)
        
        # çæèååçå¯è§å        vis = self._visualize_spaces(frame_buffer[-1], fused_spaces)
        
        return {
            'spaces': fused_spaces,
            'occupied_count': sum(1 for s in fused_spaces if s['occupied']),
            'empty_count': sum(1 for s in fused_spaces if not s['occupied']),
            'visualization': vis
        }
    
    def handle_occlusion(self, image, space, occlusion_type='partial'):
        """
        å¤çé®æ¡æåµ
        
        Args:
            image: è¾å¥å¾å
            space: åè½¦ä½ä¿¡æ            occlusion_type: é®æ¡ç±»å ('partial', 'full', 'shadow')
        
        Returns:
            result: å¤çç»æ
        """
        x1, y1, x2, y2 = space['bbox']
        roi = image[y1:y2, x1:x2]
        
        if occlusion_type == 'shadow':
            # é´å½±è¡¥å¿
            lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
            l_channel = lab[:, :, 0]
            
            # CLAHEå¢å¼º
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            lab[:, :, 0] = clahe.apply(l_channel)
            
            roi_enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            
        elif occlusion_type == 'partial':
            # é¨åé®æ¡ - ä½¿ç¨å¾åä¿®å¤
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
            mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=2)
            
            roi_enhanced = cv2.inpaint(roi, mask, 3, cv2.INPAINT_TELEA)
            
        else:
            roi_enhanced = roi
        
        # éæ°åæ
        space_copy = space.copy()
        space_copy['bbox'] = (0, 0, roi.shape[1], roi.shape[0])
        
        result = self._analyze_space(
            roi_enhanced, 
            cv2.cvtColor(roi_enhanced, cv2.COLOR_BGR2GRAY),
            space_copy, 
            space['id']
        )
        
        return result


class BackgroundSubtractor:
    """èæ¯åé¤å¨ï¼ç¨äºæ£æµç§»å¨ç©ä½ååè½¦ä½ç¶æ""
    
    def __init__(self, method='mog2'):
        """
        åå§åèæ¯åé¤å¨
        
        Args:
            method: æ¹æ³ ('mog2', 'knn', 'gmg')
        """
        if method == 'mog2':
            self.subtractor = cv2.createBackgroundSubtractorMOG2(
                history=500, varThreshold=16, detectShadows=True
            )
        elif method == 'knn':
            self.subtractor = cv2.createBackgroundSubtractorKNN(
                history=500, dist2Threshold=400.0, detectShadows=True
            )
        else:
            self.subtractor = cv2.createBackgroundSubtractorMOG2()
    
    def apply(self, frame):
        """åºç¨èæ¯åé¤"""
        fg_mask = self.subtractor.apply(frame)
        
        # å½¢æå­¦æä½å»é¤åªå£°
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        return fg_mask
    
    def detect_changes(self, frame, roi_bbox):
        """æ£æµROIåºååçåå"""
        fg_mask = self.apply(frame)
        
        x1, y1, x2, y2 = roi_bbox
        roi_mask = fg_mask[y1:y2, x1:x2]
        
        # è®¡ç®ååæ¯ä¾
        change_ratio = np.sum(roi_mask > 0) / (roi_mask.shape[0] * roi_mask.shape[1])
        
        return change_ratio, roi_mask
