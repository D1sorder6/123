# -*- coding: utf-8 -*-
"""
停车场图像处理系统 - 主程序
数字图像处理课程项目

功能：
1. 停车位区域分析与占用判断
2. 候选车牌区域提取与识别
3. 频域增强与滤波
4. 多帧融合与复杂场景处理
5. 交互式界面
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
import sys

# 导入自定义模块
from preprocessing import ImagePreprocessor
from parking_space_detector import ParkingSpaceDetector
from license_plate_recognizer import LicensePlateRecognizer
from frequency_domain import FrequencyDomainProcessor
from utils import ImageUtils, PerformanceEvaluator


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='停车场图像处理系统')
    parser.add_argument('--image', '-i', type=str, help='输入图像路径')
    parser.add_argument('--video', '-v', type=str, help='输入视频路径')
    parser.add_argument('--mode', '-m', type=str, default='all',
                       choices=['parking', 'plate', 'frequency', 'all'],
                       help='处理模式: parking-停车位检测, plate-车牌识别, frequency-频域处理, all-全部')
    parser.add_argument('--output', '-o', type=str, default='../output',
                       help='输出目录')
    parser.add_argument('--gui', '-g', action='store_true',
                       help='启动图形界面')
    parser.add_argument('--day-night', '-d', action='store_true',
                       help='进行白天/夜间图像对比分析')
    parser.add_argument('--multi-frame', '-mf', action='store_true',
                       help='启用多帧融合')
    parser.add_argument('--auto-params', '-ap', action='store_true',
                       help='启用自动参数调节')
    
    return parser.parse_args()


class ParkingLotSystem:
    """停车场图像处理系统主类"""
    
    def __init__(self, output_dir='../output'):
        """初始化系统"""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 初始化各模块
        self.preprocessor = ImagePreprocessor()
        self.parking_detector = ParkingSpaceDetector()
        self.plate_recognizer = LicensePlateRecognizer()
        self.freq_processor = FrequencyDomainProcessor()
        self.utils = ImageUtils()
        self.evaluator = PerformanceEvaluator()
        
        print("停车场图像处理系统初始化完成")
    
    def process_image(self, image_path, mode='all', **kwargs):
        """
        处理单张图像
        
        Args:
            image_path: 图像路径
            mode: 处理模式
            **kwargs: 额外参数
        
        Returns:
            results: 处理结果字典
        """
        print(f"\n{'='*60}")
        print(f"正在处理图像: {image_path}")
        print(f"{'='*60}")
        
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            print(f"错误: 无法读取图像 {image_path}")
            return None
        
        results = {
            'original': image.copy(),
            'image_path': image_path
        }
        
        # 1. 预处理
        print("\n[1/5] 图像预处理...")
        preprocessed = self.preprocessor.preprocess(image, **kwargs)
        results['preprocessed'] = preprocessed
        
        # 2. 停车位检测
        if mode in ['parking', 'all']:
            print("\n[2/5] 停车位检测...")
            parking_result = self.parking_detector.detect(
                image, preprocessed, **kwargs
            )
            results['parking'] = parking_result
        
        # 3. 车牌识别
        if mode in ['plate', 'all']:
            print("\n[3/5] 车牌识别...")
            plate_result = self.plate_recognizer.recognize(
                image, preprocessed, **kwargs
            )
            results['plate'] = plate_result
        
        # 4. 频域处理
        if mode in ['frequency', 'all']:
            print("\n[4/5] 频域增强与滤波...")
            freq_result = self.freq_processor.process(
                preprocessed, **kwargs
            )
            results['frequency'] = freq_result
        
        # 5. 结果可视化与保存
        print("\n[5/5] 结果可视化...")
        self.visualize_results(results)
        
        return results
    
    def process_video(self, video_path, mode='all', multi_frame=False, **kwargs):
        """
        处理视频
        
        Args:
            video_path: 视频路径
            mode: 处理模式
            multi_frame: 是否启用多帧融合
            **kwargs: 额外参数
        """
        print(f"\n{'='*60}")
        print(f"正在处理视频: {video_path}")
        print(f"{'='*60}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"错误: 无法打开视频 {video_path}")
            return
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"视频信息: {frame_count}帧 {fps:.2f} FPS")
        
        frame_buffer = []
        results_buffer = []
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_idx += 1
            if frame_idx % 5 != 0:  # 每5帧处理一次，提高效率
                continue
            
            print(f"处理帧 {frame_idx}/{frame_count}...", end='\r')
            
            # 单帧处理
            result = self.process_frame(frame, mode, **kwargs)
            
            if multi_frame:
                frame_buffer.append(frame)
                results_buffer.append(result)
                
                # 多帧融合（使用最近5帧）
                if len(frame_buffer) >= 5:
                    fused_result = self.parking_detector.multi_frame_fusion(
                        frame_buffer, results_buffer
                    )
                    result['fused'] = fused_result
                    frame_buffer.pop(0)
                    results_buffer.pop(0)
        
        cap.release()
        print(f"\n视频处理完成，共处理 {frame_idx} 帧")
    
    def process_frame(self, frame, mode='all', **kwargs):
        """处理单帧"""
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
        白天/夜间图像效果对比分析
        
        Args:
            day_image_path: 白天图像路径
            night_image_path: 夜间图像路径
        """
        print("\n" + "="*60)
        print("白天/夜间图像效果对比分析")
        print("="*60)
        
        # 读取图像
        day_img = cv2.imread(day_image_path)
        night_img = cv2.imread(night_image_path)
        
        if day_img is None or night_img is None:
            print("错误: 无法读取图像")
            return
        
        # 调整大小一致
        h, w = day_img.shape[:2]
        night_img = cv2.resize(night_img, (w, h))
        
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        
        # 原始图像
        axes[0, 0].imshow(cv2.cvtColor(day_img, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('白天 - 原始图像')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(cv2.cvtColor(night_img, cv2.COLOR_BGR2RGB))
        axes[0, 1].set_title('夜间 - 原始图像')
        axes[0, 1].axis('off')
        
        # 亮度分析
        day_gray = cv2.cvtColor(day_img, cv2.COLOR_BGR2GRAY)
        night_gray = cv2.cvtColor(night_img, cv2.COLOR_BGR2GRAY)
        
        day_brightness = np.mean(day_gray)
        night_brightness = np.mean(night_gray)
        
        axes[0, 2].bar(['白天', '夜间'], [day_brightness, night_brightness], 
                      color=['gold', 'navy'], alpha=0.7)
        axes[0, 2].set_title('平均亮度对比')
        axes[0, 2].set_ylabel('亮度值')
        
        # 直方图对比
        axes[1, 0].hist(day_gray.ravel(), 256, [0, 256], color='gold', alpha=0.7)
        axes[1, 0].set_title('白天 - 亮度直方图')
        axes[1, 0].set_xlabel('像素值')
        axes[1, 0].set_ylabel('频数')
        
        axes[1, 1].hist(night_gray.ravel(), 256, [0, 256], color='navy', alpha=0.7)
        axes[1, 1].set_title('夜间 - 亮度直方图')
        axes[1, 1].set_xlabel('像素值')
        axes[1, 1].set_ylabel('频数')
        
        # 增强后对比
        day_enhanced = self.preprocessor.enhance_low_light(day_img)
        night_enhanced = self.preprocessor.enhance_low_light(night_img)
        
        axes[1, 2].imshow(cv2.cvtColor(night_enhanced, cv2.COLOR_BGR2RGB))
        axes[1, 2].set_title('夜间 - 增强后')
        axes[1, 2].axis('off')
        
        # 边缘检测对比
        day_edges = cv2.Canny(day_gray, 50, 150)
        night_edges = cv2.Canny(self.preprocessor.enhance_low_light(night_img)[:,:,0], 50, 150)
        
        axes[2, 0].imshow(day_edges, cmap='gray')
        axes[2, 0].set_title('白天 - 边缘检测')
        axes[2, 0].axis('off')
        
        axes[2, 1].imshow(night_edges, cmap='gray')
        axes[2, 1].set_title('夜间 - 边缘检测(增强后)')
        axes[2, 1].axis('off')
        
        # 边缘数量统计
        day_edge_count = np.sum(day_edges > 0)
        night_edge_count = np.sum(night_edges > 0)
        
        axes[2, 2].bar(['白天边缘', '夜间边缘(增强后)'], 
                      [day_edge_count, night_edge_count],
                      color=['gold', 'navy'], alpha=0.7)
        axes[2, 2].set_title('边缘像素数量对比')
        axes[2, 2].set_ylabel('边缘像素数')
        
        plt.tight_layout()
        output_path = self.output_dir / 'day_night_comparison.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\n对比分析结果已保存: {output_path}")
        plt.show()
        
        # 输出统计信息
        print("\n统计信息:")
        print(f"  白天平均亮度: {day_brightness:.2f}")
        print(f"  夜间平均亮度: {night_brightness:.2f}")
        print(f"  亮度差异: {abs(day_brightness - night_brightness):.2f}")
        print(f"  白天边缘像素: {day_edge_count}")
        print(f"  夜间边缘像素(增强后): {night_edge_count}")
    
    def visualize_results(self, results):
        """可视化处理结果"""
        fig_count = 1
        
        # 创建子图
        if 'parking' in results and 'plate' in results:
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        elif 'parking' in results or 'plate' in results:
            fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        else:
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            axes = np.array([axes])
        
        axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]
        ax_idx = 0
        
        # 显示原始图像
        if ax_idx < len(axes):
            axes[ax_idx].imshow(cv2.cvtColor(results['original'], cv2.COLOR_BGR2RGB))
            axes[ax_idx].set_title('原始图像')
            axes[ax_idx].axis('off')
            ax_idx += 1
        
        # 显示预处理结果
        if ax_idx < len(axes):
            if len(results['preprocessed'].shape) == 3:
                axes[ax_idx].imshow(cv2.cvtColor(results['preprocessed'], cv2.COLOR_BGR2RGB))
            else:
                axes[ax_idx].imshow(results['preprocessed'], cmap='gray')
            axes[ax_idx].set_title('预处理后')
            axes[ax_idx].axis('off')
            ax_idx += 1
        
        # 显示停车位检测结果
        if 'parking' in results and ax_idx < len(axes):
            axes[ax_idx].imshow(cv2.cvtColor(results['parking']['visualization'], cv2.COLOR_BGR2RGB))
            occupied = results['parking']['occupied_count']
            empty = results['parking']['empty_count']
            axes[ax_idx].set_title(f'停车位检测(占用:{occupied} 空闲:{empty})')
            axes[ax_idx].axis('off')
            ax_idx += 1
        
        # 显示车牌识别结果
        if 'plate' in results and ax_idx < len(axes):
            axes[ax_idx].imshow(cv2.cvtColor(results['plate']['visualization'], cv2.COLOR_BGR2RGB))
            plate_text = results['plate'].get('plate_text', '未识别')
            axes[ax_idx].set_title(f'车牌识别: {plate_text}')
            axes[ax_idx].axis('off')
            ax_idx += 1
        
        # 显示频域处理结果
        if 'frequency' in results and ax_idx < len(axes):
            freq_vis = results['frequency']['visualization']
            axes[ax_idx].imshow(cv2.cvtColor(freq_vis, cv2.COLOR_BGR2RGB))
            axes[ax_idx].set_title('频域增强结果')
            axes[ax_idx].axis('off')
            ax_idx += 1
        
        plt.tight_layout()
        
        # 保存结果
        input_name = Path(results['image_path']).stem
        output_path = self.output_dir / f'result_{input_name}.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"结果已保存: {output_path}")
        
        plt.show()


def main():
    """主函数"""
    args = parse_arguments()
    
    # 启动GUI模式
    if args.gui:
        print("启动图形界面...")
        try:
            from gui import ParkingLotGUI
            app = ParkingLotGUI()
            app.run()
        except ImportError as e:
            print(f"无法启动GUI: {e}")
            print("请确保已安装tkinter")
        return
    
    # 初始化系统
    system = ParkingLotSystem(output_dir=args.output)
    
    # 白天/夜间对比模式
    if args.day_night:
        day_path = input("请输入白天图像路径: ").strip()
        night_path = input("请输入夜间图像路径: ").strip()
        system.compare_day_night(day_path, night_path)
        return
    
    # 处理图像
    if args.image:
        kwargs = {
            'auto_params': args.auto_params
        }
        system.process_image(args.image, mode=args.mode, **kwargs)
    
    # 处理视频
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
        print("请提供输入图像或视频路径，或使用 --gui 启动图形界面")
        print("示例:")
        print("  python main.py -i parking.jpg")
        print("  python main.py -v parking.mp4 -m parking")
        print("  python main.py --gui")


if __name__ == '__main__':
    main()
