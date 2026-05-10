# -*- coding: utf-8 -*-
"""
图像预处理模块
包含灰度化、滤波、增强、去噪等功能
"""

import cv2
import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter


class ImagePreprocessor:
    """图像预处理类"""
    
    def __init__(self):
        """初始化预处理器"""
        self.default_params = {
            'gaussian_kernel': (5, 5),
            'gaussian_sigma': 1.0,
            'median_kernel': 5,
            'bilateral_d': 9,
            'bilateral_sigma_color': 75,
            'bilateral_sigma_space': 75,
            'clahe_clip': 2.0,
            'clahe_grid': (8, 8),
            'morph_kernel': (5, 5)
        }
    
    def preprocess(self, image, method='standard', auto_params=False, **kwargs):
        """
        综合预处理流程
        
        Args:
            image: 输入图像 (BGR格式)
            method: 预处理方法 ('standard', 'night', 'shadow', 'rainy')
            auto_params: 是否自动调节参数
            **kwargs: 额外参数
        
        Returns:
            preprocessed: 预处理后的图像
        """
        if auto_params:
            params = self.auto_adjust_params(image)
        else:
            params = self.default_params.copy()
            params.update(kwargs)
        
        result = image.copy()
        
        # 根据不同场景选择预处理方法
        if method == 'night':
            result = self.enhance_low_light(result)
            result = self.reduce_noise(result, method='bilateral')
        elif method == 'shadow':
            result = self.shadow_removal(result)
            result = self.reduce_noise(result, method='gaussian')
        elif method == 'rainy':
            result = self.rain_removal(result)
            result = self.reduce_noise(result, method='median')
        else:  # standard
            result = self.reduce_noise(result, method='gaussian')
            result = self.enhance_contrast(result)
        
        return result
    
    def grayscale(self, image):
        """灰度化"""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image
    
    def reduce_noise(self, image, method='gaussian', **kwargs):
        """
        降噪处理
        
        Args:
            image: 输入图像
            method: 降噪方法 ('gaussian', 'median', 'bilateral', 'nlmeans')
        """
        params = self.default_params.copy()
        params.update(kwargs)
        
        if method == 'gaussian':
            return cv2.GaussianBlur(
                image, 
                params['gaussian_kernel'], 
                params['gaussian_sigma']
            )
        
        elif method == 'median':
            return cv2.medianBlur(image, params['median_kernel'])
        
        elif method == 'bilateral':
            return cv2.bilateralFilter(
                image,
                params['bilateral_d'],
                params['bilateral_sigma_color'],
                params['bilateral_sigma_space']
            )
        
        elif method == 'nlmeans':
            # 非局部均值去噪（效果更好但较慢）
            if len(image.shape) == 3:
                return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
            else:
                return cv2.fastNlMeansDenoising(image, None, 10, 7, 21)
        
        return image
    
    def enhance_contrast(self, image, method='clahe', **kwargs):
        """
        对比度增强
        
        Args:
            image: 输入图像
            method: 增强方法 ('clahe', 'histeq', 'gamma')
        """
        params = self.default_params.copy()
        params.update(kwargs)
        
        is_color = len(image.shape) == 3
        
        if method == 'clahe':
            # CLAHE (对比度受限的自适应直方图均衡化)
            clahe = cv2.createCLAHE(
                clipLimit=params['clahe_clip'],
                tileGridSize=params['clahe_grid']
            )
            
            if is_color:
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                lab[:, :, 0] = clahe.apply(lab[:, :, 0])
                return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            else:
                return clahe.apply(image)
        
        elif method == 'histeq':
            # 直方图均衡化
            if is_color:
                ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
                ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
                return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
            else:
                return cv2.equalizeHist(image)
        
        elif method == 'gamma':
            # Gamma校正
            gamma = kwargs.get('gamma', 1.2)
            inv_gamma = 1.0 / gamma
            table = np.array([
                ((i / 255.0) ** inv_gamma) * 255 
                for i in np.arange(0, 256)
            ]).astype("uint8")
            return cv2.LUT(image, table)
        
        return image
    
    def enhance_low_light(self, image, method='msrcr', **kwargs):
        """
        低光照增强（适用于夜间图像）
        
        Args:
            image: 输入图像
            method: 增强方法 ('msrcr', 'gamma', 'retinex')
        """
        if method == 'gamma':
            # Gamma校正增强暗部
            return self.enhance_contrast(image, method='gamma', gamma=0.6)
        
        elif method == 'msrcr':
            # 多尺度Retinex with Color Restoration (MSRCR)
            return self._msrcr(image, **kwargs)
        
        elif method == 'retinex':
            # 简单Retinex
            return self._retinex(image)
        
        return image
    
    def _retinex(self, image, sigma=30):
        """Retinex算法"""
        result = np.float32(image)
        
        for i in range(3):
            channel = result[:, :, i]
            log_channel = np.log(channel + 1)
            log_blur = np.log(cv2.GaussianBlur(channel, (0, 0), sigma) + 1)
            result[:, :, i] = (log_channel - log_blur) * 128 + 128
        
        result = np.clip(result, 0, 255).astype(np.uint8)
        return result
    
    def _msrcr(self, image, sigma_list=[15, 80, 250], alpha=125, beta=46):
        """MSRCR算法"""
        image = np.float32(image) + 1.0
        retinex = np.zeros_like(image)
        
        for sigma in sigma_list:
            blur = cv2.GaussianBlur(image, (0, 0), sigma)
            retinex += np.log10(image) - np.log10(blur + 1.0)
        
        retinex = retinex / len(sigma_list)
        
        # Color Restoration
        sum_image = np.sum(image, axis=2, keepdims=True)
        color_restoration = beta * (np.log10(alpha * image) - np.log10(sum_image))
        
        result = retinex * color_restoration
        result = (result - np.min(result)) / (np.max(result) - np.min(result)) * 255
        return np.clip(result, 0, 255).astype(np.uint8)
    
    def shadow_removal(self, image, **kwargs):
        """
        阴影去除
        
        Args:
            image: 输入图像
        """
        # 使用形态学闭运算估计背景
        gray = self.grayscale(image)
        
        # 大核闭运算获取背景
        kernel_size = kwargs.get('shadow_kernel', 25)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
        
        # 背景减除
        diff = 255 - cv2.subtract(background, gray)
        
        # 恢复原图色彩
        if len(image.shape) == 3:
            result = image.copy()
            for i in range(3):
                result[:, :, i] = cv2.multiply(
                    image[:, :, i].astype(np.float32) / (gray + 1e-5),
                    diff.astype(np.float32)
                ).astype(np.uint8)
            return result
        
        return diff
    
    def rain_removal(self, image, **kwargs):
        """
        雨滴去除
        
        Args:
            image: 输入图像
        """
        # 使用引导滤波去除雨滴
        gray = self.grayscale(image)
        
        # 检测高频噪声（雨滴）
        kernel = np.ones((3, 3), np.float32) / 9
        smoothed = cv2.filter2D(gray, -1, kernel)
        
        # 高频成分
        high_freq = cv2.subtract(gray, smoothed)
        
        # 阈值处理去除雨滴
        _, mask = cv2.threshold(high_freq, 30, 255, cv2.THRESH_BINARY)
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
        
        # 修复
        if len(image.shape) == 3:
            result = cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)
        else:
            result = cv2.inpaint(
                cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), 
                mask, 3, cv2.INPAINT_TELEA
            )
            result = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
        
        return result
    
    def morphological_operation(self, image, operation='close', **kwargs):
        """
        形态学操作
        
        Args:
            image: 输入图像
            operation: 操作类型 ('erode', 'dilate', 'open', 'close', 'gradient')
        """
        params = self.default_params.copy()
        params.update(kwargs)
        
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, 
            params['morph_kernel']
        )
        
        if operation == 'erode':
            return cv2.erode(image, kernel, iterations=1)
        elif operation == 'dilate':
            return cv2.dilate(image, kernel, iterations=1)
        elif operation == 'open':
            return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
        elif operation == 'close':
            return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
        elif operation == 'gradient':
            return cv2.morphologyEx(image, cv2.MORPH_GRADIENT, kernel)
        
        return image
    
    def auto_adjust_params(self, image):
        """
        自动调节预处理参数
        
        Args:
            image: 输入图像
        
        Returns:
            params: 自动调节后的参数
        """
        params = self.default_params.copy()
        gray = self.grayscale(image)
        
        # 分析图像统计特征
        mean_brightness = np.mean(gray)
        std_brightness = np.std(gray)
        noise_level = self._estimate_noise(gray)
        
        print(f"  图像分析 - 平均亮度: {mean_brightness:.1f}, 标准差: {std_brightness:.1f}, 噪声水平: {noise_level:.2f}")
        
        # 根据图像特征调整参数
        # 亮度调节
        if mean_brightness < 80:  # 暗图像
            params['clahe_clip'] = 3.0
            params['gamma'] = 0.7
        elif mean_brightness > 200:  # 亮图像
            params['clahe_clip'] = 1.5
            params['gamma'] = 1.3
        
        # 对比度调节
        if std_brightness < 40:  # 低对比度
            params['clahe_grid'] = (4, 4)
        
        # 噪声调节
        if noise_level > 10:  # 高噪声
            params['gaussian_sigma'] = 1.5
            params['median_kernel'] = 7
        
        print(f"  自动调节参数完成")
        return params
    
    def _estimate_noise(self, gray_image):
        """估计图像噪声水平"""
        # 使用Laplacian算子估计噪声
        laplacian = cv2.Laplacian(gray_image, cv2.CV_64F)
        return np.std(laplacian)


class EdgeDetector:
    """边缘检测类"""
    
    def __init__(self):
        self.methods = {
            'canny': self.canny,
            'sobel': self.sobel,
            'laplacian': self.laplacian,
            'prewitt': self.prewitt,
            'roberts': self.roberts,
            'scharr': self.scharr
        }
    
    def detect(self, image, method='canny', **kwargs):
        """
        边缘检测
        
        Args:
            image: 输入图像
            method: 检测方法
        """
        if method in self.methods:
            return self.methods[method](image, **kwargs)
        return self.canny(image, **kwargs)
    
    def canny(self, image, low_threshold=50, high_threshold=150, auto_threshold=False):
        """Canny边缘检测"""
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        if auto_threshold:
            # 自动阈值计算（基于图像中值）
            median = np.median(gray)
            low_threshold = max(0, 0.33 * median)
            high_threshold = min(255, 1.33 * median)
        
        return cv2.Canny(gray, low_threshold, high_threshold)
    
    def sobel(self, image, ksize=3):
        """Sobel边缘检测"""
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
        
        magnitude = np.sqrt(sobelx**2 + sobely**2)
        return np.uint8(np.clip(magnitude, 0, 255))
    
    def laplacian(self, image):
        """Laplacian边缘检测"""
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return np.uint8(np.absolute(laplacian))
    
    def prewitt(self, image):
        """Prewitt边缘检测"""
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        kernelx = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]])
        kernely = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]])
        
        prewittx = cv2.filter2D(gray, -1, kernelx)
        prewitty = cv2.filter2D(gray, -1, kernely)
        
        return cv2.addWeighted(prewittx, 0.5, prewitty, 0.5, 0)
    
    def roberts(self, image):
        """Roberts边缘检测"""
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        kernelx = np.array([[1, 0], [0, -1]])
        kernely = np.array([[0, 1], [-1, 0]])
        
        robertsx = cv2.filter2D(gray, -1, kernelx)
        robertsy = cv2.filter2D(gray, -1, kernely)
        
        return cv2.addWeighted(robertsx, 0.5, robertsy, 0.5, 0)
    
    def scharr(self, image):
        """Scharr边缘检测"""
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        scharrx = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
        scharry = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
        
        magnitude = np.sqrt(scharrx**2 + scharry**2)
        return np.uint8(np.clip(magnitude, 0, 255))
    
    def compare_methods(self, image):
        """
        比较不同边缘检测方法的效果
        
        Args:
            image: 输入图像
        
        Returns:
            comparison: 对比结果字典
        """
        results = {}
        for name, func in self.methods.items():
            results[name] = func(image)
        return results
