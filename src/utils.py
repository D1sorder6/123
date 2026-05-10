# -*- coding: utf-8 -*-
"""
å·¥å·å½æ°æ¨¡å
æä¾å¾åå¤çåæ§è½è¯ä¼°çè¾å©åè"""

import cv2
import numpy as np
import json
import time
from pathlib import Path
from datetime import datetime


class ImageUtils:
    """å¾åå·¥å·ç±""
    
    @staticmethod
    def resize_image(image, target_size=None, max_size=800):
        """
        è°æ´å¾åå¤§å°
        
        Args:
            image: è¾å¥å¾å
            target_size: ç®æ å°ºå¯¸ (w, h)
            max_size: æå¤§è¾¹é        """
        h, w = image.shape[:2]
        
        if target_size:
            return cv2.resize(image, target_size)
        
        # ææ¯ä¾ç¼©æ        max_dim = max(h, w)
        if max_dim > max_size:
            scale = max_size / max_dim
            new_w = int(w * scale)
            new_h = int(h * scale)
            return cv2.resize(image, (new_w, new_h))
        
        return image
    
    @staticmethod
    def draw_text(image, text, position, font_scale=0.6, color=(255, 255, 255), 
                  thickness=2, bg_color=None):
        """å¨å¾åä¸ç»å¶å¸¦èæ¯çææ¬"""
        (text_w, text_h), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        x, y = position
        
        if bg_color:
            cv2.rectangle(image, (x, y - text_h - 10), 
                         (x + text_w, y), bg_color, -1)
        
        cv2.putText(image, text, (x, y - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
        
        return image
    
    @staticmethod
    def create_grid_image(images, grid_shape, titles=None):
        """
        åå»ºå¾åç½æ ¼
        
        Args:
            images: å¾ååè¡¨
            grid_shape: ç½æ ¼å½¢ç¶ (rows, cols)
            titles: æ é¢åè¡¨
        """
        rows, cols = grid_shape
        
        # ç¡®ä¿ææå¾åå¤§å°ä¸è        target_h, target_w = images[0].shape[:2]
        resized_images = []
        
        for img in images:
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
            
            resized = cv2.resize(img, (target_w, target_h))
            
            # æ·»å æ é¢
            if titles and len(titles) > len(resized_images):
                title = titles[len(resized_images)]
                resized = ImageUtils.draw_text(
                    resized.copy(), title, (10, 30), 
                    font_scale=0.5, color=(255, 255, 255),
                    bg_color=(0, 0, 0)
                )
            
            resized_images.append(resized)
        
        # å¡«åç©ºç½
        while len(resized_images) < rows * cols:
            blank = np.zeros_like(resized_images[0])
            resized_images.append(blank)
        
        # åå»ºç½æ ¼
        grid_rows = []
        for i in range(rows):
            row_images = resized_images[i*cols:(i+1)*cols]
            grid_rows.append(np.hstack(row_images))
        
        grid_image = np.vstack(grid_rows)
        
        return grid_image
    
    @staticmethod
    def blend_images(img1, img2, alpha=0.5):
        """å¾åèå"""
        # ç¡®ä¿å¤§å°ä¸è        h, w = min(img1.shape[0], img2.shape[0]), min(img1.shape[1], img2.shape[1])
        img1 = cv2.resize(img1, (w, h))
        img2 = cv2.resize(img2, (w, h))
        
        return cv2.addWeighted(img1, alpha, img2, 1-alpha, 0)
    
    @staticmethod
    def compute_iou(box1, box2):
        """
        è®¡ç®IoU (Intersection over Union)
        
        Args:
            box1: (x1, y1, x2, y2)
            box2: (x1, y1, x2, y2)
        """
        x1_max = max(box1[0], box2[0])
        y1_max = max(box1[1], box2[1])
        x2_min = min(box1[2], box2[2])
        y2_min = min(box1[3], box2[3])
        
        inter_area = max(0, x2_min - x1_max) * max(0, y2_min - y1_max)
        
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0
    
    @staticmethod
    def apply_clahe(image, clip_limit=2.0, grid_size=(8, 8)):
        """åºç¨CLAHEå¯¹æ¯åº¦å¢å¼""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
        l = clahe.apply(l)
        
        enhanced = cv2.merge([l, a, b])
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    
    @staticmethod
    def compute_histogram(image, channels=[0], mask=None, hist_size=[256], ranges=[0, 256]):
        """è®¡ç®ç´æ¹å""
        if len(image.shape) == 3:
            hist = cv2.calcHist([image], channels, mask, hist_size, ranges)
        else:
            hist = cv2.calcHist([image], [0], mask, hist_size, ranges)
        
        return hist.flatten()
    
    @staticmethod
    def match_histograms(source, template):
        """ç´æ¹å¾å¹é""
        if len(source.shape) == 3:
            matched = cv2.cvtColor(source, cv2.COLOR_BGR2LAB)
            template_lab = cv2.cvtColor(template, cv2.COLOR_BGR2LAB)
            
            for i in range(3):
                matched[:, :, i] = cv2.createCLAHE().apply(matched[:, :, i])
            
            return cv2.cvtColor(matched, cv2.COLOR_LAB2BGR)
        else:
            return cv2.createCLAHE().apply(source)
    
    @staticmethod
    def add_noise(image, noise_type='gaussian', **kwargs):
        """
        æ·»å åªå£°
        
        Args:
            image: è¾å¥å¾å
            noise_type: åªå£°ç±»å ('gaussian', 'salt_pepper', 'poisson')
        """
        if noise_type == 'gaussian':
            mean = kwargs.get('mean', 0)
            sigma = kwargs.get('sigma', 25)
            noise = np.random.normal(mean, sigma, image.shape).astype(np.float32)
            noisy = np.float32(image) + noise
            return np.uint8(np.clip(noisy, 0, 255))
        
        elif noise_type == 'salt_pepper':
            amount = kwargs.get('amount', 0.01)
            noisy = image.copy()
            
            # çåªå£            num_salt = int(amount * image.size * 0.5)
            coords = [np.random.randint(0, i, num_salt) for i in image.shape]
            noisy[coords[0], coords[1], :] = 255
            
            # æ¤åªå£            num_pepper = int(amount * image.size * 0.5)
            coords = [np.random.randint(0, i, num_pepper) for i in image.shape]
            noisy[coords[0], coords[1], :] = 0
            
            return noisy
        
        elif noise_type == 'poisson':
            vals = len(np.unique(image))
            vals = 2 ** np.ceil(np.log2(vals))
            noisy = np.random.poisson(image * vals) / float(vals)
            return np.uint8(np.clip(noisy, 0, 255))
        
        return image


class PerformanceEvaluator:
    """æ§è½è¯ä¼°ç±""
    
    def __init__(self):
        """åå§åè¯ä¼°å¨"""
        self.metrics = {
            'parking_detection': {
                'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0
            },
            'plate_recognition': {
                'correct': 0, 'total': 0
            },
            'timing': []
        }
    
    def evaluate_parking_detection(self, predicted, ground_truth):
        """
        è¯ä¼°åè½¦ä½æ£æµæ§è½
        
        Args:
            predicted: é¢æµç»æåè¡¨ [(id, occupied, bbox), ...]
            ground_truth: çå®æ ç­¾åè¡¨ [(id, occupied, bbox), ...]
        """
        for pred in predicted:
            pred_id, pred_occ, pred_bbox = pred
            
            # æ¥æ¾å¯¹åºççå®æ ç­            match = None
            for gt in ground_truth:
                gt_id, gt_occ, gt_bbox = gt
                if gt_id == pred_id:
                    match = gt
                    break
            
            if match is None:
                self.metrics['parking_detection']['fp'] += 1
                continue
            
            gt_id, gt_occ, gt_bbox = match
            
            if pred_occ == gt_occ:
                if pred_occ:
                    self.metrics['parking_detection']['tp'] += 1
                else:
                    self.metrics['parking_detection']['tn'] += 1
            else:
                if pred_occ:
                    self.metrics['parking_detection']['fp'] += 1
                else:
                    self.metrics['parking_detection']['fn'] += 1
    
    def evaluate_plate_recognition(self, predicted_text, ground_truth_text):
        """è¯ä¼°è½¦çè¯å«æ§è½"""
        self.metrics['plate_recognition']['total'] += 1
        
        if predicted_text == ground_truth_text:
            self.metrics['plate_recognition']['correct'] += 1
    
    def add_timing(self, operation, elapsed_time):
        """æ·»å è®¡æ¶ä¿¡æ¯"""
        self.metrics['timing'].append({
            'operation': operation,
            'time': elapsed_time,
            'timestamp': datetime.now().isoformat()
        })
    
    def compute_metrics(self):
        """è®¡ç®æ§è½ææ """
        results = {}
        
        # åè½¦ä½æ£æµææ         pd_metrics = self.metrics['parking_detection']
        tp, fp, fn, tn = pd_metrics['tp'], pd_metrics['fp'], pd_metrics['fn'], pd_metrics['tn']
        
        total = tp + fp + fn + tn
        if total > 0:
            results['parking_detection'] = {
                'accuracy': (tp + tn) / total if total > 0 else 0,
                'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
                'recall': tp / (tp + fn) if (tp + fn) > 0 else 0,
                'f1_score': 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0,
                'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn
            }
        
        # è½¦çè¯å«ææ 
        pr_metrics = self.metrics['plate_recognition']
        if pr_metrics['total'] > 0:
            results['plate_recognition'] = {
                'accuracy': pr_metrics['correct'] / pr_metrics['total'],
                'correct': pr_metrics['correct'],
                'total': pr_metrics['total']
            }
        
        # æ¶é´æ§è½
        if self.metrics['timing']:
            avg_time = np.mean([t['time'] for t in self.metrics['timing']])
            results['timing'] = {
                'average_time': avg_time,
                'total_operations': len(self.metrics['timing'])
            }
        
        return results
    
    def print_report(self):
        """æå°è¯ä¼°æ¥å"""
        results = self.compute_metrics()
        
        print("\n" + "="*60)
        print("æ§è½è¯ä¼°æ¥å")
        print("="*60)
        
        if 'parking_detection' in results:
            pd = results['parking_detection']
            print("\nåè½¦ä½æ£æµæ§è½:")
            print(f"  åç¡®ç(Accuracy):  {pd['accuracy']:.4f}")
            print(f"  ç²¾ç¡®ç(Precision): {pd['precision']:.4f}")
            print(f"  å¬åç(Recall):    {pd['recall']:.4f}")
            print(f"  F1åæ°:             {pd['f1_score']:.4f}")
            print(f"  æ··æ·ç©éµ: TP={pd['tp']}, FP={pd['fp']}, FN={pd['fn']}, TN={pd['tn']}")
        
        if 'plate_recognition' in results:
            pr = results['plate_recognition']
            print("\nè½¦çè¯å«æ§è½:")
            print(f"  åç¡®ç {pr['accuracy']:.4f} ({pr['correct']}/{pr['total']})")
        
        if 'timing' in results:
            tm = results['timing']
            print(f"\næ¶é´æ§è½:")
            print(f"  å¹³åå¤çæ¶é´: {tm['average_time']:.4f}ç§)
            print(f"  æ»æä½æ¬¡æ {tm['total_operations']}")
        
        print("="*60)
    
    def save_report(self, output_path):
        """ä¿å­è¯ä¼°æ¥åå°æä»""
        results = self.compute_metrics()
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"è¯ä¼°æ¥åå·²ä¿å­ {output_path}")


class DataAugmentation:
    """æ°æ®å¢å¼ºç±""
    
    @staticmethod
    def rotate(image, angle_range=(-15, 15)):
        """éæºæè½¬"""
        angle = np.random.uniform(angle_range[0], angle_range[1])
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_CONSTANT)
    
    @staticmethod
    def flip(image, horizontal=True):
        """ç¿»è½¬"""
        if horizontal:
            return cv2.flip(image, 1)
        return cv2.flip(image, 0)
    
    @staticmethod
    def scale(image, scale_range=(0.8, 1.2)):
        """éæºç¼©æ¾"""
        scale = np.random.uniform(scale_range[0], scale_range[1])
        h, w = image.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)
        resized = cv2.resize(image, (new_w, new_h))
        
        # è£åªæå¡«åå°åå°ºå¯        result = np.zeros_like(image)
        y_offset = (new_h - h) // 2 if new_h > h else 0
        x_offset = (new_w - w) // 2 if new_w > w else 0
        
        y_start = max(0, (h - new_h) // 2)
        x_start = max(0, (w - new_w) // 2)
        
        y_end = min(h, y_start + new_h)
        x_end = min(w, x_start + new_w)
        
        result[y_start:y_end, x_start:x_end] = resized[
            y_offset:y_offset+y_end-y_start, 
            x_offset:x_offset+x_end-x_start
        ]
        
        return result
    
    @staticmethod
    def brightness(image, factor_range=(0.7, 1.3)):
        """éæºäº®åº¦è°æ´"""
        factor = np.random.uniform(factor_range[0], factor_range[1])
        return np.clip(image * factor, 0, 255).astype(np.uint8)
    
    @staticmethod
    def contrast(image, factor_range=(0.7, 1.3)):
        """éæºå¯¹æ¯åº¦è°æ""
        factor = np.random.uniform(factor_range[0], factor_range[1])
        mean = np.mean(image)
        return np.clip((image - mean) * factor + mean, 0, 255).astype(np.uint8)
    
    @staticmethod
    def random_augment(image, num_ops=3):
        """éæºç»åå¢å¼º"""
        ops = [
            lambda img: DataAugmentation.rotate(img),
            lambda img: DataAugmentation.flip(img),
            lambda img: DataAugmentation.scale(img),
            lambda img: DataAugmentation.brightness(img),
            lambda img: DataAugmentation.contrast(img)
        ]
        
        selected_ops = np.random.choice(len(ops), num_ops, replace=False)
        result = image.copy()
        
        for op_idx in selected_ops:
            result = ops[op_idx](result)
        
        return result


class VideoCapture:
    """è§é¢æè·å·¥å·ç±""
    
    def __init__(self, source=0):
        """
        åå§åè§é¢æè        
        Args:
            source: è§é¢æº(0ä¸ºæåå¤´ï¼æè§é¢æä»¶è·¯å¾)
        """
        self.cap = cv2.VideoCapture(source)
        self.frame_count = 0
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    def read(self):
        """è¯»åä¸å¸""
        ret, frame = self.cap.read()
        if ret:
            self.frame_count += 1
        return ret, frame
    
    def release(self):
        """éæ¾èµæº"""
        self.cap.release()
    
    def get_frame_position(self):
        """è·åå½åå¸§ä½ç½""
        return self.frame_count
    
    def set_frame_position(self, frame_number):
        """è®¾ç½®å¸§ä½ç½""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        self.frame_count = frame_number
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


class Logger:
    """æ¥å¿è®°å½ç±""
    
    def __init__(self, log_file=None):
        """åå§åæ¥å¿è®°å½å¨"""
        self.log_file = log_file
        self.logs = []
    
    def log(self, message, level='INFO'):
        """è®°å½æ¥å¿"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_entry = f"[{timestamp}] [{level}] {message}"
        
        print(log_entry)
        self.logs.append(log_entry)
        
        if self.log_file:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(log_entry + '\n')
    
    def info(self, message):
        """è®°å½ä¿¡æ¯æ¥å¿"""
        self.log(message, 'INFO')
    
    def warning(self, message):
        """è®°å½è­¦åæ¥å¿"""
        self.log(message, 'WARNING')
    
    def error(self, message):
        """è®°å½éè¯¯æ¥å¿"""
        self.log(message, 'ERROR')
    
    def save(self, output_path):
        """ä¿å­æ¥å¿å°æä»""
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(self.logs))
