# -*- coding: utf-8 -*-
"""
停车位检测模块
实现停车位区域分析、占用判断、多帧融合等功能
"""

import cv2
import numpy as np
from scipy import stats
from collections import deque


class ParkingSpaceDetector:
    """停车位检测类"""
    
    def __init__(self):
        """初始化检测器"""
        self.parking_spaces = []  # 停车位列表
        self.history = deque(maxlen=10)  # 历史记录用于多帧融合
        self.detection_params = {
            'min_area': 5000,
            'max_area': 50000,
            'aspect_ratio_range': (1.5, 4.0),
            'confidence_threshold': 0.6
        }
    
    def detect(self, original_image, preprocessed_image, 
               auto_detect_spaces=True, **kwargs):
        """
        检测停车位
        
        Args:
            original_image: 原始图像
            preprocessed_image: 预处理后的图像
            auto_detect_spaces: 是否自动检测停车位区域
            **kwargs: 额外参数
        
        Returns:
            result: 检测结果字典
        """
        result = {
            'spaces': [],
            'occupied_count': 0,
            'empty_count': 0,
            'confidence_scores': [],
            'visualization': original_image.copy()
        }
        
        # 自动检测或手动标注停车位
        if auto_detect_spaces or not self.parking_spaces:
            self.parking_spaces = self._detect_parking_spaces(
                preprocessed_image, **kwargs
            )
        
        # 如果没有检测到停车位，使用默认区域
        if not self.parking_spaces:
            self.parking_spaces = self._get_default_spaces(original_image.shape)
        
        # 分析每个停车位
        for space_id, space in enumerate(self.parking_spaces):
            space_info = self._analyze_space(
                original_image, preprocessed_image, space, space_id
            )
            result['spaces'].append(space_info)
            
            if space_info['occupied']:
                result['occupied_count'] += 1
            else:
                result['empty_count'] += 1
            
            result['confidence_scores'].append(space_info['confidence'])
        
        # 生成可视化结果
        result['visualization'] = self._visualize_spaces(
            original_image, result['spaces']
        )
        
        # 添加到历史记录
        self.history.append(result['spaces'])
        
        return result
    
    def _detect_parking_spaces(self, image, **kwargs):
        """
        自动检测停车位区域
        
        使用边缘检测、霍夫变换和形态学操作识别停车位线条
        """
        spaces = []
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 边缘检测
        edges = cv2.Canny(gray, 50, 150)
        
        # 形态学闭运算连接线条
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # 霍夫直线检测
        lines = cv2.HoughLinesP(
            edges, 1, np.pi/180, 
            threshold=50, 
            minLineLength=50, 
            maxLineGap=30
        )
        
        if lines is not None:
            # 提取水平线和垂直线
            horizontal_lines = []
            vertical_lines = []
            
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
                
                if angle < 20 or angle > 160:  # 水平线
                    horizontal_lines.append(line[0])
                elif 70 < angle < 110:  # 垂直线
                    vertical_lines.append(line[0])
            
            # 基于线条交点推断停车位
            spaces = self._infer_spaces_from_lines(
                horizontal_lines, vertical_lines, image.shape
            )
        
        # 如果霍夫变换未检测到足够线条，使用轮廓检测
        if len(spaces) < 2:
            spaces = self._detect_spaces_by_contours(image, **kwargs)
        
        return spaces
    
    def _infer_spaces_from_lines(self, h_lines, v_lines, shape):
        """从线条推断停车位区域"""
        spaces = []
        
        # 简化：根据垂直线划分区域
        if len(v_lines) >= 2:
            # 按x坐标排序
            v_lines_sorted = sorted(v_lines, key=lambda l: (l[0] + l[2]) / 2)
            
            # 提取x坐标
            x_coords = []
            for line in v_lines_sorted:
                x = int((line[0] + line[2]) / 2)
                if not x_coords or abs(x - x_coords[-1]) > 50:
                    x_coords.append(x)
            
            # 创建停车位区域
            h, w = shape[:2]
            y_top = int(h * 0.2)
            y_bottom = int(h * 0.8)
            
            for i in range(len(x_coords) - 1):
                x1 = x_coords[i]
                x2 = x_coords[i + 1]
                
                # 检查区域大小是否合理
                width = x2 - x1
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
        """通过轮廓检测停车位"""
        spaces = []
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 二值化
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # 形态学操作
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        # 查找轮廓
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        h, w = image.shape[:2]
        space_id = 0
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            
            # 过滤小轮廓和大轮廓
            if not (self.detection_params['min_area'] <= area <= 
                   self.detection_params['max_area']):
                continue
            
            # 获取边界框
            x, y, cw, ch = cv2.boundingRect(cnt)
            aspect_ratio = cw / ch
            
            # 检查长宽比是否符合停车位特征
            if (self.detection_params['aspect_ratio_range'][0] <= aspect_ratio <= 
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
        """生成默认停车位区域（当自动检测失败时）"""
        spaces = []
        h, w = shape[:2]
        
        # 模拟3个停车位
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
        分析单个停车位状态
        
        Args:
            original: 原始图像
            preprocessed: 预处理后的图像
            space: 停车位信息
            space_id: 停车位ID
        
        Returns:
            space_info: 停车位状态信息
        """
        x1, y1, x2, y2 = space['bbox']
        
        # 确保坐标在图像范围内
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(original.shape[1], x2), min(original.shape[0], y2)
        
        # 提取停车位区域
        roi_orig = original[y1:y2, x1:x2]
        roi_pre = preprocessed[y1:y2, x1:x2] if len(preprocessed.shape) == 2 else \
                   cv2.cvtColor(preprocessed[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        
        # 计算多种特征
        features = self._extract_features(roi_orig, roi_pre)
        
        # 基于特征判断占用状态
        occupied, confidence = self._classify_space(features)
        
        space_info = {
            'id': space_id,
            'bbox': (x1, y1, x2, y2),
            'occupied': occupied,
            'confidence': confidence,
            'features': features
        }
        
        return space_info
    
    def _extract_features(self, roi_orig, roi_pre):
        """提取停车位特征"""
        features = {}
        
        # 1. 边缘密度
        edges = cv2.Canny(roi_pre, 50, 150)
        features['edge_density'] = np.sum(edges > 0) / (roi_pre.shape[0] * roi_pre.shape[1])
        
        # 2. 纹理复杂度（使用标准差）
        features['texture_complexity'] = np.std(roi_pre)
        
        # 3. 颜色变化
        if len(roi_orig.shape) == 3:
            hsv = cv2.cvtColor(roi_orig, cv2.COLOR_BGR2HSV)
            features['color_variance'] = np.var(hsv[:, :, 1])  # 饱和度方差
        else:
            features['color_variance'] = 0
        
        # 4. 车辆检测特征（利用Haar特征或简单分类器）
        features['vehicle_score'] = self._compute_vehicle_score(roi_pre)
        
        # 5. 背景差异
        features['intensity_mean'] = np.mean(roi_pre)
        
        return features
    
    def _compute_vehicle_score(self, roi):
        """计算车辆存在的可能性分数"""
        # 使用简单的启发式方法
        # 车辆通常具有明显的水平和垂直边缘
        
        sobelx = cv2.Sobel(roi, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(roi, cv2.CV_64F, 0, 1, ksize=3)
        
        horizontal_strength = np.mean(np.abs(sobelx))
        vertical_strength = np.mean(np.abs(sobely))
        
        # 车辆通常有强烈的水平和垂直边缘
        score = (horizontal_strength + vertical_strength) / 255.0
        return min(score * 2, 1.0)  # 归一化到0-1
    
    def _classify_space(self, features):
        """
        基于特征分类停车位状态
        
        Returns:
            occupied: 是否被占用
            confidence: 置信度
        """
        # 综合评分系统
        score = 0.0
        
        # 1. 边缘密度权重 (0-30分)
        # 有车辆时边缘密度通常较高
        edge_score = min(features['edge_density'] * 300, 30)
        score += edge_score
        
        # 2. 纹理复杂度权重 (0-25分)
        # 车辆表面纹理比空地面复杂
        texture_score = min(features['texture_complexity'] / 2.5, 25)
        score += texture_score
        
        # 3. 车辆检测分数权重 (0-30分)
        vehicle_score = features['vehicle_score'] * 30
        score += vehicle_score
        
        # 4. 颜色变化权重 (0-15分)
        color_score = min(features['color_variance'] / 100, 15)
        score += color_score
        
        # 归一化到 0-1
        normalized_score = score / 100.0
        
        # 判断是否占用
        threshold = self.detection_params['confidence_threshold']
        occupied = normalized_score > threshold
        
        if occupied:
            confidence = min(normalized_score, 1.0)
        else:
            confidence = min(1.0 - normalized_score, 1.0)
        
        return occupied, confidence
    
    def _draw_chinese_text(self, img, text, position, font_size=18, color=(255, 255, 255)):
        """
        在图像上绘制中文文本（使用PIL，因为OpenCV不支持中文）
        
        Args:
            img: 输入图像(BGR格式)
            text: 要绘制的文本
            position: (x, y)位置
            font_size: 字体大小
            color: 文本颜色(BGR)
        """
        try:
            from PIL import Image, ImageDraw, ImageFont
            import os
            
            img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(img_pil)
            
            # 尝试加载中文字体
            font = None
            font_paths = [
                'C:/Windows/Fonts/msyh.ttc',
                'C:/Windows/Fonts/simhei.ttf',
                'C:/Windows/Fonts/simsun.ttc',
            ]
            for fp in font_paths:
                if os.path.exists(fp):
                    font = ImageFont.truetype(fp, font_size)
                    break
            if font is None:
                font = ImageFont.load_default()
            
            # PIL颜色是RGB
            pil_color = (color[2], color[1], color[0])
            draw.text(position, text, fill=pil_color, font=font)
            
            return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        except Exception:
            # 如果PIL失败，返回原图
            return img
    
    def _visualize_spaces(self, image, spaces):
        """可视化停车位状态"""
        vis = image.copy()
        
        for space in spaces:
            x1, y1, x2, y2 = space['bbox']
            
            # 根据状态选择颜色
            if space['occupied']:
                color = (0, 0, 255)  # 红色 - 占用
                status = "OCCUPIED(占用)"
            else:
                color = (0, 255, 0)  # 绿色 - 空闲
                status = "EMPTY(空闲)"
            
            # 绘制边界
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            
            # 显示ID和状态 - 使用PIL绘制中文
            label = f"ID:{space['id']} {status}"
            vis = self._draw_chinese_text(vis, label, (x1, y1 - 25), font_size=16, color=(255, 255, 255))
        
        # 添加统计信息
        occupied_count = sum(1 for s in spaces if s['occupied'])
        empty_count = len(spaces) - occupied_count
        
        stats_text = f"Total: {len(spaces)} | Occupied: {occupied_count} | Empty: {empty_count}"
        vis = self._draw_chinese_text(vis, stats_text, (10, 5), font_size=20, color=(255, 255, 255))
        
        return vis
    
    def multi_frame_fusion(self, frame_buffer, results_buffer):
        """
        多帧融合提高检测稳定性
        
        Args:
            frame_buffer: 帧缓冲区
            results_buffer: 结果缓冲区
        
        Returns:
            fused_result: 融合后的结果
        """
        if len(results_buffer) < 2:
            return results_buffer[-1] if results_buffer else None
        
        # 获取最新的停车位配置
        latest_spaces = results_buffer[-1]['spaces']
        num_spaces = len(latest_spaces)
        
        # 对每个停车位进行时间融合
        fused_spaces = []
        
        for space_id in range(num_spaces):
            votes = []
            confidences = []
            
            for result in results_buffer:
                if space_id < len(result['spaces']):
                    space = result['spaces'][space_id]
                    votes.append(1 if space['occupied'] else 0)
                    confidences.append(space['confidence'])
            
            # 多数投票
            avg_vote = np.mean(votes) if votes else 0
            avg_confidence = np.mean(confidences) if confidences else 0
            
            # 融合决策
            occupied = avg_vote > 0.5
            
            space_info = latest_spaces[space_id].copy()
            space_info['occupied'] = occupied
            space_info['confidence'] = avg_confidence
            space_info['fused'] = True
            
            fused_spaces.append(space_info)
        
        # 生成融合后的可视化
        vis = self._visualize_spaces(frame_buffer[-1], fused_spaces)
        
        return {
            'spaces': fused_spaces,
            'occupied_count': sum(1 for s in fused_spaces if s['occupied']),
            'empty_count': sum(1 for s in fused_spaces if not s['occupied']),
            'visualization': vis
        }
    
    def handle_occlusion(self, image, space, occlusion_type='partial'):
        """
        处理遮挡情况
        
        Args:
            image: 输入图像
            space: 停车位信息
            occlusion_type: 遮挡类型 ('partial', 'full', 'shadow')
        
        Returns:
            result: 处理结果
        """
        x1, y1, x2, y2 = space['bbox']
        roi = image[y1:y2, x1:x2]
        
        if occlusion_type == 'shadow':
            # 阴影补偿
            lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
            l_channel = lab[:, :, 0]
            
            # CLAHE增强
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            lab[:, :, 0] = clahe.apply(l_channel)
            
            roi_enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            
        elif occlusion_type == 'partial':
            # 部分遮挡 - 使用图像修复
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
            mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=2)
            
            roi_enhanced = cv2.inpaint(roi, mask, 3, cv2.INPAINT_TELEA)
            
        else:
            roi_enhanced = roi
        
        # 重新分析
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
    """背景减除器，用于检测移动物体和停车位状态"""
    
    def __init__(self, method='mog2'):
        """
        初始化背景减除器
        
        Args:
            method: 方法 ('mog2', 'knn', 'gmg')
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
        """应用背景减除"""
        fg_mask = self.subtractor.apply(frame)
        
        # 形态学操作去除噪声
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        return fg_mask
    
    def detect_changes(self, frame, roi_bbox):
        """检测ROI区域内的变化"""
        fg_mask = self.apply(frame)
        
        x1, y1, x2, y2 = roi_bbox
        roi_mask = fg_mask[y1:y2, x1:x2]
        
        # 计算变化比例
        change_ratio = np.sum(roi_mask > 0) / (roi_mask.shape[0] * roi_mask.shape[1])
        
        return change_ratio, roi_mask
