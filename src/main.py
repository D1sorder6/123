# -*- coding: utf-8 -*-
"""
åè½¦åºå¾åå¤çç³»ç»- ä¸»ç¨åºæ°å­å¾åå¤çè¯¾ç¨é¡¹ç®

åè½ï¼1. åè½¦ä½åºååæä¸å ç¨å¤æ­
2. åéè½¦çåºåæåä¸è¯å«
3. é¢åå¢å¼ºä¸æ»¤æ³4. å¤å¸§èåä¸å¤æåºæ¯å¤ç5. äº¤äºå¼çé"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
import sys

# å¯¼å¥èªå®ä¹æ¨¡åfrom preprocessing import ImagePreprocessor
from parking_space_detector import ParkingSpaceDetector
from license_plate_recognizer import LicensePlateRecognizer
from frequency_domain import FrequencyDomainProcessor
from utils import ImageUtils, PerformanceEvaluator


def parse_arguments():
    """è§£æå½ä»¤è¡åæ""
    parser = argparse.ArgumentParser(description='åè½¦åºå¾åå¤çç³»ç»)
    parser.add_argument('--image', '-i', type=str, help='è¾å¥å¾åè·¯å¾')
    parser.add_argument('--video', '-v', type=str, help='è¾å¥è§é¢è·¯å¾')
    parser.add_argument('--mode', '-m', type=str, default='all',
                       choices=['parking', 'plate', 'frequency', 'all'],
                       help='å¤çæ¨¡å¼: parking-åè½¦ä½æ£æµ plate-è½¦çè¯å«, frequency-é¢åå¤ç, all-å¨é¨')
    parser.add_argument('--output', '-o', type=str, default='../output',
                       help='è¾åºç®å½')
    parser.add_argument('--gui', '-g', action='store_true',
                       help='å¯å¨å¾å½¢çé¢')
    parser.add_argument('--day-night', '-d', action='store_true',
                       help='è¿è¡ç½å¤©/å¤é´å¾åå¯¹æ¯åæ')
    parser.add_argument('--multi-frame', '-mf', action='store_true',
                       help='å¯ç¨å¤å¸§èå')
    parser.add_argument('--auto-params', '-ap', action='store_true',
                       help='å¯ç¨èªå¨åæ°è°è')
    
    return parser.parse_args()


class ParkingLotSystem:
    """åè½¦åºå¾åå¤çç³»ç»ä¸»ç±""
    
    def __init__(self, output_dir='../output'):
        """åå§åç³»ç»""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # åå§ååæ¨¡å
        self.preprocessor = ImagePreprocessor()
        self.parking_detector = ParkingSpaceDetector()
        self.plate_recognizer = LicensePlateRecognizer()
        self.freq_processor = FrequencyDomainProcessor()
        self.utils = ImageUtils()
        self.evaluator = PerformanceEvaluator()
        
        print("âåè½¦åºå¾åå¤çç³»ç»åå§åå®æ")
    
    def process_image(self, image_path, mode='all', **kwargs):
        """
        å¤çåå¼ å¾å
        
        Args:
            image_path: å¾åè·¯å¾
            mode: å¤çæ¨¡å¼
            **kwargs: é¢å¤åæ°
        
        Returns:
            results: å¤çç»æå­å¸
        """
        print(f"\n{'='*60}")
        print(f"æ­£å¨å¤çå¾å: {image_path}")
        print(f"{'='*60}")
        
        # è¯»åå¾å
        image = cv2.imread(image_path)
        if image is None:
            print(f"éè¯¯: æ æ³è¯»åå¾å {image_path}")
            return None
        
        results = {
            'original': image.copy(),
            'image_path': image_path
        }
        
        # 1. é¢å¤ç        print("\n[1/5] å¾åé¢å¤ç..")
        preprocessed = self.preprocessor.preprocess(image, **kwargs)
        results['preprocessed'] = preprocessed
        
        # 2. åè½¦ä½æ£æµ        if mode in ['parking', 'all']:
            print("\n[2/5] åè½¦ä½æ£æµ..")
            parking_result = self.parking_detector.detect(
                image, preprocessed, **kwargs
            )
            results['parking'] = parking_result
        
        # 3. è½¦çè¯å«
        if mode in ['plate', 'all']:
            print("\n[3/5] è½¦çè¯å«...")
            plate_result = self.plate_recognizer.recognize(
                image, preprocessed, **kwargs
            )
            results['plate'] = plate_result
        
        # 4. é¢åå¤ç
        if mode in ['frequency', 'all']:
            print("\n[4/5] é¢åå¢å¼ºä¸æ»¤æ³..")
            freq_result = self.freq_processor.process(
                preprocessed, **kwargs
            )
            results['frequency'] = freq_result
        
        # 5. ç»æå¯è§åä¸ä¿å­
        print("\n[5/5] ç»æå¯è§å..")
        self.visualize_results(results)
        
        return results
    
    def process_video(self, video_path, mode='all', multi_frame=False, **kwargs):
        """
        å¤çè§é¢
        
        Args:
            video_path: è§é¢è·¯å¾
            mode: å¤çæ¨¡å¼
            multi_frame: æ¯å¦å¯ç¨å¤å¸§èå
            **kwargs: é¢å¤åæ°
        """
        print(f"\n{'='*60}")
        print(f"æ­£å¨å¤çè§é¢: {video_path}")
        print(f"{'='*60}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"éè¯¯: æ æ³æå¼è§é¢ {video_path}")
            return
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"è§é¢ä¿¡æ¯: {frame_count}å¸ {fps:.2f} FPS")
        
        frame_buffer = []
        results_buffer = []
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_idx += 1
            if frame_idx % 5 != 0:  # æ¯å¸§å¤çä¸æ¬¡ï¼æé«æç
                continue
            
            print(f"å¤çå¸{frame_idx}/{frame_count}...", end='\r')
            
            # åå¸§å¤ç
            result = self.process_frame(frame, mode, **kwargs)
            
            if multi_frame:
                frame_buffer.append(frame)
                results_buffer.append(result)
                
                # å¤å¸§èåï¼ä½¿ç¨æè¿å¸§ï¼
                if len(frame_buffer) >= 5:
                    fused_result = self.parking_detector.multi_frame_fusion(
                        frame_buffer, results_buffer
                    )
                    result['fused'] = fused_result
                    frame_buffer.pop(0)
                    results_buffer.pop(0)
        
        cap.release()
        print(f"\nâè§é¢å¤çå®æï¼å±å¤ç {frame_idx} å¸)
    
    def process_frame(self, frame, mode='all', **kwargs):
        """å¤çåå¸§"""
        preprocessed = self.preprocessor.preprocess(frame, **kwargs)
        result = {'preprocessed': preprocessed}
        
        if mode in ['parking', 'all']:
            result['parking'] = self.parking_detector.detect(
                frame, preprocessed, **kwargs
            )
        
        if mode in ['plate', 'all']:
            result['plate'] = self.plate_recognizer.recognize(
                frame, preprocessed, **kwargs
            )
        
        return result
    
    def compare_day_night(self, day_image_path, night_image_path):
        """
        ç½å¤©/å¤é´å¾åææå¯¹æ¯åæ
        
        Args:
            day_image_path: ç½å¤©å¾åè·¯å¾
            night_image_path: å¤é´å¾åè·¯å¾
        """
        print("\n" + "="*60)
        print("ç½å¤©/å¤é´å¾åææå¯¹æ¯åæ")
        print("="*60)
        
        # è¯»åå¾å
        day_img = cv2.imread(day_image_path)
        night_img = cv2.imread(night_image_path)
        
        if day_img is None or night_img is None:
            print("éè¯¯: æ æ³è¯»åå¾å")
            return
        
        # è°æ´å¤§å°ä¸è        h, w = day_img.shape[:2]
        night_img = cv2.resize(night_img, (w, h))
        
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        
        # åå§å¾å
        axes[0, 0].imshow(cv2.cvtColor(day_img, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('ç½å¤© - åå§å¾å')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(cv2.cvtColor(night_img, cv2.COLOR_BGR2RGB))
        axes[0, 1].set_title('å¤é´ - åå§å¾å')
        axes[0, 1].axis('off')
        
        # äº®åº¦åæ
        day_gray = cv2.cvtColor(day_img, cv2.COLOR_BGR2GRAY)
        night_gray = cv2.cvtColor(night_img, cv2.COLOR_BGR2GRAY)
        
        day_brightness = np.mean(day_gray)
        night_brightness = np.mean(night_gray)
        
        axes[0, 2].bar(['ç½å¤©', 'å¤é´'], [day_brightness, night_brightness], 
                      color=['gold', 'navy'], alpha=0.7)
        axes[0, 2].set_title('å¹³åäº®åº¦å¯¹æ¯')
        axes[0, 2].set_ylabel('äº®åº¦å)
        
        # ç´æ¹å¾å¯¹æ¯        axes[1, 0].hist(day_gray.ravel(), 256, [0, 256], color='gold', alpha=0.7)
        axes[1, 0].set_title('ç½å¤© - äº®åº¦ç´æ¹å)
        axes[1, 0].set_xlabel('åç´ å)
        axes[1, 0].set_ylabel('é¢æ°')
        
        axes[1, 1].hist(night_gray.ravel(), 256, [0, 256], color='navy', alpha=0.7)
        axes[1, 1].set_title('å¤é´ - äº®åº¦ç´æ¹å)
        axes[1, 1].set_xlabel('åç´ å)
        axes[1, 1].set_ylabel('é¢æ°')
        
        # å¢å¼ºåå¯¹æ¯        day_enhanced = self.preprocessor.enhance_low_light(day_img)
        night_enhanced = self.preprocessor.enhance_low_light(night_img)
        
        axes[1, 2].imshow(cv2.cvtColor(night_enhanced, cv2.COLOR_BGR2RGB))
        axes[1, 2].set_title('å¤é´ - å¢å¼ºå)
        axes[1, 2].axis('off')
        
        # è¾¹ç¼æ£æµå¯¹æ¯        day_edges = cv2.Canny(day_gray, 50, 150)
        night_edges = cv2.Canny(self.preprocessor.enhance_low_light(night_img)[:,:,0], 50, 150)
        
        axes[2, 0].imshow(day_edges, cmap='gray')
        axes[2, 0].set_title('ç½å¤© - è¾¹ç¼æ£æµ)
        axes[2, 0].axis('off')
        
        axes[2, 1].imshow(night_edges, cmap='gray')
        axes[2, 1].set_title('å¤é´ - è¾¹ç¼æ£æµå¢å¼ºå')
        axes[2, 1].axis('off')
        
        # è¾¹ç¼æ°éç»è®¡
        day_edge_count = np.sum(day_edges > 0)
        night_edge_count = np.sum(night_edges > 0)
        
        axes[2, 2].bar(['ç½å¤©è¾¹ç¼', 'å¤é´è¾¹ç¼(å¢å¼ºå'], 
                      [day_edge_count, night_edge_count],
                      color=['gold', 'navy'], alpha=0.7)
        axes[2, 2].set_title('è¾¹ç¼åç´ æ°éå¯¹æ¯')
        axes[2, 2].set_ylabel('è¾¹ç¼åç´ æ)
        
        plt.tight_layout()
        output_path = self.output_dir / 'day_night_comparison.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\nâå¯¹æ¯åæç»æå·²ä¿å­ {output_path}")
        plt.show()
        
        # è¾åºç»è®¡ä¿¡æ¯
        print("\nç»è®¡ä¿¡æ¯:")
        print(f"  ç½å¤©å¹³åäº®åº¦: {day_brightness:.2f}")
        print(f"  å¤é´å¹³åäº®åº¦: {night_brightness:.2f}")
        print(f"  äº®åº¦å·®å¼: {abs(day_brightness - night_brightness):.2f}")
        print(f"  ç½å¤©è¾¹ç¼åç´ : {day_edge_count}")
        print(f"  å¤é´è¾¹ç¼åç´ (å¢å¼ºå: {night_edge_count}")
    
    def visualize_results(self, results):
        """å¯è§åå¤çç»æ""
        fig_count = 1
        
        # åå»ºå­å¾
        if 'parking' in results and 'plate' in results:
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        elif 'parking' in results or 'plate' in results:
            fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        else:
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            axes = np.array([axes])
        
        axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]
        ax_idx = 0
        
        # æ¾ç¤ºåå§å¾å
        if ax_idx < len(axes):
            axes[ax_idx].imshow(cv2.cvtColor(results['original'], cv2.COLOR_BGR2RGB))
            axes[ax_idx].set_title('åå§å¾å')
            axes[ax_idx].axis('off')
            ax_idx += 1
        
        # æ¾ç¤ºé¢å¤çç»æ        if ax_idx < len(axes):
            if len(results['preprocessed'].shape) == 3:
                axes[ax_idx].imshow(cv2.cvtColor(results['preprocessed'], cv2.COLOR_BGR2RGB))
            else:
                axes[ax_idx].imshow(results['preprocessed'], cmap='gray')
            axes[ax_idx].set_title('é¢å¤çå')
            axes[ax_idx].axis('off')
            ax_idx += 1
        
        # æ¾ç¤ºåè½¦ä½æ£æµç»æ        if 'parking' in results and ax_idx < len(axes):
            axes[ax_idx].imshow(cv2.cvtColor(results['parking']['visualization'], cv2.COLOR_BGR2RGB))
            occupied = results['parking']['occupied_count']
            empty = results['parking']['empty_count']
            axes[ax_idx].set_title(f'åè½¦ä½æ£æµ(å ç¨:{occupied} ç©ºé²:{empty})')
            axes[ax_idx].axis('off')
            ax_idx += 1
        
        # æ¾ç¤ºè½¦çè¯å«ç»æ
        if 'plate' in results and ax_idx < len(axes):
            axes[ax_idx].imshow(cv2.cvtColor(results['plate']['visualization'], cv2.COLOR_BGR2RGB))
            plate_text = results['plate'].get('plate_text', 'æªè¯å)
            axes[ax_idx].set_title(f'è½¦çè¯å«: {plate_text}')
            axes[ax_idx].axis('off')
            ax_idx += 1
        
        # æ¾ç¤ºé¢åå¤çç»æ
        if 'frequency' in results and ax_idx < len(axes):
            freq_vis = results['frequency']['visualization']
            axes[ax_idx].imshow(cv2.cvtColor(freq_vis, cv2.COLOR_BGR2RGB))
            axes[ax_idx].set_title('é¢åå¢å¼ºç»æ')
            axes[ax_idx].axis('off')
            ax_idx += 1
        
        plt.tight_layout()
        
        # ä¿å­ç»æ
        input_name = Path(results['image_path']).stem
        output_path = self.output_dir / f'result_{input_name}.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"âç»æå·²ä¿å­ {output_path}")
        
        plt.show()


def main():
    """ä¸»å½æ""
    args = parse_arguments()
    
    # å¯å¨GUIæ¨¡å¼
    if args.gui:
        print("å¯å¨å¾å½¢çé¢...")
        try:
            from gui import ParkingLotGUI
            app = ParkingLotGUI()
            app.run()
        except ImportError as e:
            print(f"æ æ³å¯å¨GUI: {e}")
            print("è¯·ç¡®ä¿å·²å®è£tkinter")
        return
    
    # åå§åç³»ç»    system = ParkingLotSystem(output_dir=args.output)
    
    # ç½å¤©/å¤é´å¯¹æ¯æ¨¡å¼
    if args.day_night:
        day_path = input("è¯·è¾å¥ç½å¤©å¾åè·¯å¾ ").strip()
        night_path = input("è¯·è¾å¥å¤é´å¾åè·¯å¾ ").strip()
        system.compare_day_night(day_path, night_path)
        return
    
    # å¤çå¾å
    if args.image:
        kwargs = {
            'auto_params': args.auto_params
        }
        system.process_image(args.image, mode=args.mode, **kwargs)
    
    # å¤çè§é¢
    elif args.video:
        kwargs = {
            'auto_params': args.auto_params
        }
        system.process_video(
            args.video, 
            mode=args.mode, 
            multi_frame=args.multi_frame,
            **kwargs
        )
    else:
        print("è¯·æä¾è¾å¥å¾åæè§é¢è·¯å¾ï¼æä½¿ç¨ --gui å¯å¨å¾å½¢çé¢")
        print("ç¤ºä¾:")
        print("  python main.py -i parking.jpg")
        print("  python main.py -v parking.mp4 -m parking")
        print("  python main.py --gui")


if __name__ == '__main__':
    main()
