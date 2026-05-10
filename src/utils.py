# -*- coding: utf-8 -*-
"""
工具函数模块
提供图像处理和性能评估的辅助功能
"""

import cv2
import numpy as np
import json
import time
from pathlib import Path
from datetime import datetime


class ImageUtils:
    """图像工具类"""
    
    @staticmethod
    def resize_image(image, target_size=None, max_size=800):
        """
        调整图像大小
        
        Args:
            image: 输入图像
            target_size: 目标尺寸 (w, h)
            max_size: 最大边长
        """
        h, w = image.shape[:2]
        
        if target_size:
            return cv2.resize(image, target_size)
        
        # 按比例缩放
        max_dim = max(h, w)
        if max_dim > max_size:
            scale = max_size / max_dim
            new_w = int(w * scale)
            new_h = int(h * scale)
            return cv2.resize(image, (new_w, new_h))
        
        return image
    
    @staticmethod
    def draw_text(image, text, position, font_scale=0.6, color=(255, 255, 255), 
                  thickness=2, bg_color=None):
        """在图像上绘制带背景的文本"""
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
        创建图像网格
        
        Args:
            images: 图像列表
            grid_shape: 网格形状 (rows, cols)
            titles: 标题列表
        """
        rows, cols = grid_shape
        
        # 确保所有图像大小一致
        target_h, target_w = images[0].shape[:2]
        resized_images = []
        
        for img in images:
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
            
            resized = cv2.resize(img, (target_w, target_h))
            resized_images.append(resized)
        
        # 创建网格
        grid = np.zeros((rows * target_h, cols * target_w, 3), dtype=np.uint8)
        
        for idx, img in enumerate(resized_images):
            if idx >= rows * cols:
                break
            
            row = idx // cols
            col = idx % cols
            
            y1 = row * target_h
            y2 = y1 + target_h
            x1 = col * target_w
            x2 = x1 + target_w
            
            grid[y1:y2, x1:x2] = img
            
            # 添加标题
            if titles and idx < len(titles):
                cv2.putText(grid, titles[idx], (x1 + 5, y1 + 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return grid
    
    @staticmethod
    def save_results(results, output_dir, filename_prefix='result'):
        """
        保存处理结果
        
        Args:
            results: 结果字典
            output_dir: 输出目录
            filename_prefix: 文件名前缀
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 保存图像
        for key, value in results.items():
            if isinstance(value, np.ndarray):
                if len(value.shape) == 2:
                    value = cv2.cvtColor(value, cv2.COLOR_GRAY2BGR)
                
                filename = f"{filename_prefix}_{key}_{timestamp}.jpg"
                cv2.imwrite(str(output_dir / filename), value)
        
        # 保存统计数据
        stats = {k: v for k, v in results.items() if not isinstance(v, np.ndarray)}
        if stats:
            stats_file = output_dir / f"{filename_prefix}_stats_{timestamp}.json"
            with open(stats_file, 'w', encoding='utf-8') as f:
                json.dump(stats, f, ensure_ascii=False, indent=2)
    
    @staticmethod
    def convert_for_display(image):
        """转换图像用于显示"""
        if len(image.shape) == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        return image


class PerformanceEvaluator:
    """性能评估器"""
    
    def __init__(self):
        """初始化评估器"""
        self.metrics = {}
        self.start_time = None
    
    def start_timer(self):
        """开始计时"""
        self.start_time = time.time()
    
    def stop_timer(self, operation_name='operation'):
        """停止计时并记录"""
        if self.start_time is None:
            return 0
        
        elapsed = time.time() - self.start_time
        
        if operation_name not in self.metrics:
            self.metrics[operation_name] = []
        
        self.metrics[operation_name].append(elapsed)
        self.start_time = None
        
        return elapsed
    
    def calculate_psnr(self, original, processed):
        """
        计算峰值信噪比(PSNR)
        
        Args:
            original: 原始图像
            processed: 处理后图像
        
        Returns:
            psnr: PSNR值(dB)
        """
        mse = np.mean((original.astype(np.float64) - processed.astype(np.float64)) ** 2)
        
        if mse == 0:
            return float('inf')
        
        max_pixel = 255.0
        psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
        
        return psnr
    
    def calculate_ssim(self, original, processed):
        """
        计算结构相似性(SSIM)
        
        Args:
            original: 原始图像
            processed: 处理后图像
        
        Returns:
            ssim: SSIM值
        """
        # 转换为灰度图
        if len(original.shape) == 3:
            original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
            processed_gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        else:
            original_gray = original
            processed_gray = processed
        
        # 计算均值
        mu1 = np.mean(original_gray)
        mu2 = np.mean(processed_gray)
        
        # 计算方差和协方差
        sigma1_sq = np.var(original_gray)
        sigma2_sq = np.var(processed_gray)
        sigma12 = np.cov(original_gray.ravel(), processed_gray.ravel())[0, 1]
        
        # SSIM常数
        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2
        
        # 计算SSIM
        numerator = (2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)
        denominator = (mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2)
        
        ssim = numerator / denominator
        
        return ssim
    
    def calculate_iou(self, pred_mask, gt_mask):
        """
        计算交并比(IoU)
        
        Args:
            pred_mask: 预测掩模
            gt_mask: 真实掩模
        
        Returns:
            iou: IoU值
        """
        intersection = np.logical_and(pred_mask, gt_mask).sum()
        union = np.logical_or(pred_mask, gt_mask).sum()
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def calculate_accuracy(self, pred, gt):
        """
        计算准确率
        
        Args:
            pred: 预测值
            gt: 真实值
        
        Returns:
            accuracy: 准确率
        """
        correct = np.sum(pred == gt)
        total = pred.size
        
        return correct / total
    
    def calculate_precision_recall(self, pred, gt, positive_class=1):
        """
        计算精确率和召回率
        
        Args:
            pred: 预测值
            gt: 真实值
            positive_class: 正类标签
        
        Returns:
            precision: 精确率
            recall: 召回率
        """
        true_positive = np.sum((pred == positive_class) & (gt == positive_class))
        false_positive = np.sum((pred == positive_class) & (gt != positive_class))
        false_negative = np.sum((pred != positive_class) & (gt == positive_class))
        
        precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) > 0 else 0
        recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) > 0 else 0
        
        return precision, recall
    
    def get_summary(self):
        """获取性能摘要"""
        summary = {}
        
        for operation, times in self.metrics.items():
            summary[operation] = {
                'mean': np.mean(times),
                'std': np.std(times),
                'min': np.min(times),
                'max': np.max(times),
                'count': len(times)
            }
        
        return summary
    
    def save_report(self, output_path):
        """保存性能报告"""
        summary = self.get_summary()
        
        report_lines = [
            "=" * 50,
            "性能评估报告",
            "=" * 50,
            f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            ""
        ]
        
        for operation, stats in summary.items():
            report_lines.extend([
                f"操作: {operation}",
                f"  执行次数: {stats['count']}",
                f"  平均耗时: {stats['mean']:.4f}s",
                f"  标准差: {stats['std']:.4f}s",
                f"  最小耗时: {stats['min']:.4f}s",
                f"  最大耗时: {stats['max']:.4f}s",
                ""
            ])
        
        report_text = "\n".join(report_lines)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        return report_text


class DataLogger:
    """数据记录器"""
    
    def __init__(self, log_file=None):
        """
        初始化记录器
        
        Args:
            log_file: 日志文件路径
        """
        self.log_file = log_file
        self.logs = []
    
    def log(self, message, level='INFO'):
        """记录日志"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_entry = f"[{timestamp}] [{level}] {message}"
        
        self.logs.append(log_entry)
        print(log_entry)
        
        if self.log_file:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(log_entry + '\n')
    
    def save_logs(self, output_path):
        """保存日志"""
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(self.logs))
