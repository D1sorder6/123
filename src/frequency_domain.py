# -*- coding: utf-8 -*-
"""
频域处理模块
实现频域增强、滤波器设计与效果比较
"""

import cv2
import numpy as np
from scipy import fftpack
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt


class FrequencyDomainProcessor:
    """频域处理器"""
    
    def __init__(self):
        """初始化处理器"""
        self.filter_types = {
            'ideal_lowpass': self._ideal_lowpass,
            'ideal_highpass': self._ideal_highpass,
            'butterworth_lowpass': self._butterworth_lowpass,
            'butterworth_highpass': self._butterworth_highpass,
            'gaussian_lowpass': self._gaussian_lowpass,
            'gaussian_highpass': self._gaussian_highpass,
            'homomorphic': self._homomorphic_filter
        }
    
    def process(self, image, operations=None, **kwargs):
        """
        频域处理主函数
        
        Args:
            image: 输入图像
            operations: 操作列表
            **kwargs: 额外参数
        
        Returns:
            result: 处理结果字典
        """
        if operations is None:
            operations = ['dft', 'spectrum', 'filter', 'idft']
        
        result = {
            'original': image.copy() if len(image.shape) == 3 else 
                       cv2.cvtColor(image, cv2.COLOR_GRAY2BGR),
            'spectrum': None,
            'filtered_spectrum': None,
            'filtered_image': None,
            'visualization': None
        }
        
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # 1. 计算DFT
        if 'dft' in operations:
            print("  计算离散傅里叶变换(DFT)...")
            dft, spectrum = self._compute_dft(gray)
            result['dft'] = dft
            result['spectrum'] = spectrum
        
        # 2. 频域滤波
        if 'filter' in operations:
            print("  应用频域滤波器...")
            filter_type = kwargs.get('filter_type', 'butterworth_lowpass')
            cutoff = kwargs.get('cutoff', 30)
            order = kwargs.get('order', 2)
            
            filtered_dft, mask = self.apply_filter(
                dft, filter_type, cutoff, order
            )
            
            result['filtered_dft'] = filtered_dft
            result['filter_mask'] = mask
            result['filtered_spectrum'] = self._compute_spectrum(filtered_dft)
        
        # 3. 逆DFT
        if 'idft' in operations:
            print("  计算逆离散傅里叶变换(IDFT)...")
            filtered_image = self._compute_idft(filtered_dft)
            result['filtered_image'] = np.uint8(np.clip(filtered_image, 0, 255))
        
        # 4. 生成可视化
        result['visualization'] = self._visualize_frequency_results(result)
        
        return result
    
    def _compute_dft(self, image):
        """
        计算二维离散傅里叶变换
        
        Args:
            image: 输入灰度图像
        
        Returns:
            dft: DFT结果
            spectrum: 幅度谱
        """
        # 转换为浮点数
        f = np.float32(image)
        
        # 计算DFT
        dft = cv2.dft(f, flags=cv2.DFT_COMPLEX_OUTPUT)
        
        # 中心化
        dft_shift = np.fft.fftshift(dft)
        
        # 计算幅度谱
        spectrum = self._compute_spectrum(dft_shift)
        
        return dft_shift, spectrum
    
    def _compute_spectrum(self, dft):
        """计算幅度谱"""
        magnitude = cv2.magnitude(dft[:, :, 0], dft[:, :, 1])
        spectrum = 20 * np.log(magnitude + 1)
        return np.uint8(np.clip(spectrum, 0, 255))
    
    def _compute_idft(self, dft):
        """
        计算逆离散傅里叶变换
        
        Args:
            dft: DFT结果
        
        Returns:
            image: 还原的图像
        """
        # 反中心化
        dft_ishift = np.fft.ifftshift(dft)
        
        # 计算IDFT
        idft = cv2.idft(dft_ishift)
        
        # 取幅度
        image = cv2.magnitude(idft[:, :, 0], idft[:, :, 1])
        
        # 归一化
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        
        return image
    
    def apply_filter(self, dft, filter_type, cutoff=30, order=2):
        """
        应用频域滤波器
        
        Args:
            dft: DFT结果
            filter_type: 滤波器类型
            cutoff: 截止频率
            order: 滤波器阶数
        
        Returns:
            filtered_dft: 滤波后的DFT
            mask: 滤波器掩模
        """
        rows, cols = dft.shape[:2]
        crow, ccol = rows // 2, cols // 2
        
        # 创建滤波器
        if filter_type in self.filter_types:
            mask = self.filter_types[filter_type](rows, cols, cutoff, order)
        else:
            mask = self._butterworth_lowpass(rows, cols, cutoff, order)
        
        # 应用滤波器
        filtered_dft = dft * mask
        
        return filtered_dft, mask
    
    def _ideal_lowpass(self, rows, cols, cutoff, order=2):
        """理想低通滤波器"""
        mask = np.zeros((rows, cols, 2), np.float32)
        crow, ccol = rows // 2, cols // 2
        
        for i in range(rows):
            for j in range(cols):
                distance = np.sqrt((i - crow)**2 + (j - ccol)**2)
                if distance <= cutoff:
                    mask[i, j] = 1
        
        return mask
    
    def _ideal_highpass(self, rows, cols, cutoff, order=2):
        """理想高通滤波器"""
        mask = np.ones((rows, cols, 2), np.float32)
        crow, ccol = rows // 2, cols // 2
        
        for i in range(rows):
            for j in range(cols):
                distance = np.sqrt((i - crow)**2 + (j - ccol)**2)
                if distance <= cutoff:
                    mask[i, j] = 0
        
        return mask
    
    def _butterworth_lowpass(self, rows, cols, cutoff, order=2):
        """Butterworth低通滤波器"""
        mask = np.zeros((rows, cols, 2), np.float32)
        crow, ccol = rows // 2, cols // 2
        
        for i in range(rows):
            for j in range(cols):
                distance = np.sqrt((i - crow)**2 + (j - ccol)**2)
                mask[i, j] = 1 / (1 + (distance / cutoff)**(2 * order))
        
        return mask
    
    def _butterworth_highpass(self, rows, cols, cutoff, order=2):
        """Butterworth高通滤波器"""
        mask = np.zeros((rows, cols, 2), np.float32)
        crow, ccol = rows // 2, cols // 2
        
        for i in range(rows):
            for j in range(cols):
                distance = np.sqrt((i - crow)**2 + (j - ccol)**2)
                if distance > 0:
                    mask[i, j] = 1 / (1 + (cutoff / distance)**(2 * order))
                else:
                    mask[i, j] = 0
        
        return mask
    
    def _gaussian_lowpass(self, rows, cols, cutoff, order=2):
        """高斯低通滤波器"""
        mask = np.zeros((rows, cols, 2), np.float32)
        crow, ccol = rows // 2, cols // 2
        
        for i in range(rows):
            for j in range(cols):
                distance = np.sqrt((i - crow)**2 + (j - ccol)**2)
                mask[i, j] = np.exp(-(distance**2) / (2 * cutoff**2))
        
        return mask
    
    def _gaussian_highpass(self, rows, cols, cutoff, order=2):
        """高斯高通滤波器"""
        mask = np.zeros((rows, cols, 2), np.float32)
        crow, ccol = rows // 2, cols // 2
        
        for i in range(rows):
            for j in range(cols):
                distance = np.sqrt((i - crow)**2 + (j - ccol)**2)
                mask[i, j] = 1 - np.exp(-(distance**2) / (2 * cutoff**2))
        
        return mask
    
    def _homomorphic_filter(self, rows, cols, cutoff=30, order=2, 
                           rh=2.0, rl=0.5):
        """
        同态滤波器
        
        Args:
            rows, cols: 图像尺寸
            cutoff: 截止频率
            order: 阶数
            rh: 高频增益
            rl: 低频增益
        """
        mask = np.zeros((rows, cols, 2), np.float32)
        crow, ccol = rows // 2, cols // 2
        
        for i in range(rows):
            for j in range(cols):
                distance = np.sqrt((i - crow)**2 + (j - ccol)**2)
                mask[i, j] = (rh - rl) * (1 - np.exp(-(distance**2) / (2 * cutoff**2))) + rl
        
        return mask
    
    def compare_filters(self, image, cutoff=30, order=2):
        """
        比较不同滤波器的效果
        
        Args:
            image: 输入图像
            cutoff: 截止频率
            order: 滤波器阶数
        
        Returns:
            comparison: 对比结果
        """
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # 计算DFT
        dft, spectrum = self._compute_dft(gray)
        
        results = {
            'original': gray,
            'spectrum': spectrum
        }
        
        # 应用各种滤波器
        filter_names = [
            'ideal_lowpass', 'ideal_highpass',
            'butterworth_lowpass', 'butterworth_highpass',
            'gaussian_lowpass', 'gaussian_highpass'
        ]
        
        for filter_name in filter_names:
            filtered_dft, mask = self.apply_filter(dft, filter_name, cutoff, order)
            filtered_image = self._compute_idft(filtered_dft)
            filtered_spectrum = self._compute_spectrum(filtered_dft)
            
            results[filter_name] = {
                'image': np.uint8(np.clip(filtered_image, 0, 255)),
                'spectrum': filtered_spectrum,
                'mask': mask
            }
        
        return results
    
    def _visualize_frequency_results(self, result):
        """可视化频域处理结果"""
        # 创建可视化图像
        vis = result['original'].copy()
        
        if result.get('filtered_image') is not None:
            # 拼接原图和处理结果
            if len(result['filtered_image'].shape) == 2:
                filtered_bgr = cv2.cvtColor(
                    result['filtered_image'], cv2.COLOR_GRAY2BGR
                )
            else:
                filtered_bgr = result['filtered_image']
            
            vis = np.hstack([vis, filtered_bgr])
        
        return vis
    
    def create_filter_visualization(self, rows, cols, filter_type, 
                                    cutoff=30, order=2):
        """创建滤波器可视化"""
        if filter_type in self.filter_types:
            mask = self.filter_types[filter_type](rows, cols, cutoff, order)
        else:
            mask = self._butterworth_lowpass(rows, cols, cutoff, order)
        
        # 取实部进行可视化
        vis_mask = mask[:, :, 0]
        
        return np.uint8(vis_mask * 255)


class SpectrumAnalyzer:
    """频谱分析器"""
    
    def __init__(self):
        """初始化频谱分析器"""
        pass
    
    def analyze(self, image):
        """
        分析图像频谱特征
        
        Args:
            image: 输入图像
        
        Returns:
            analysis: 分析结果
        """
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # 计算DFT
        dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
        dft_shift = np.fft.fftshift(dft)
        
        # 计算幅度谱和相位谱
        magnitude = cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1])
        phase = cv2.phase(dft_shift[:, :, 0], dft_shift[:, :, 1])
        
        # 计算功率谱
        power = magnitude ** 2
        
        # 统计分析
        analysis = {
            'magnitude_spectrum': 20 * np.log(magnitude + 1),
            'phase_spectrum': phase,
            'power_spectrum': power,
            'mean_magnitude': np.mean(magnitude),
            'std_magnitude': np.std(magnitude),
            'total_power': np.sum(power),
            'dc_component': magnitude[magnitude.shape[0]//2, magnitude.shape[1]//2]
        }
        
        return analysis
    
    def detect_periodic_noise(self, image):
        """检测周期性噪声"""
        analysis = self.analyze(image)
        spectrum = analysis['magnitude_spectrum']
        
        # 寻找频谱中的峰值（周期性噪声表现为频谱中的亮点）
        # 使用简单的阈值方法
        threshold = np.mean(spectrum) + 2 * np.std(spectrum)
        peaks = spectrum > threshold
        
        # 统计峰值数量
        peak_count = np.sum(peaks)
        
        return {
            'has_periodic_noise': peak_count > 10,
            'peak_count': peak_count,
            'peaks': peaks
        }
    
    def estimate_noise_level(self, image):
        """估计噪声水平"""
        analysis = self.analyze(image)
        
        # 高频能量占比
        magnitude = analysis['magnitude_spectrum']
        rows, cols = magnitude.shape
        crow, ccol = rows // 2, cols // 2
        
        # 定义高频区域（远离中心）
        radius = min(rows, cols) // 4
        y, x = np.ogrid[:rows, :cols]
        high_freq_mask = (x - ccol)**2 + (y - crow)**2 > radius**2
        
        high_freq_energy = np.sum(magnitude[high_freq_mask])
        total_energy = np.sum(magnitude)
        
        noise_ratio = high_freq_energy / total_energy
        
        return {
            'noise_ratio': noise_ratio,
            'high_freq_energy': high_freq_energy,
            'total_energy': total_energy
        }
