# -*- coding: utf-8 -*-
"""
停车场图像处理系统
数字图像处理课程项目

模块:
- preprocessing: 图像预处理
- parking_space_detector: 停车位检测
- license_plate_recognizer: 车牌识别
- frequency_domain: 频域处理
- utils: 工具函数
- gui: 图形界面
"""

__version__ = '1.0.0'
__author__ = '数字图像处理课程组'

# 导出主要类
from .preprocessing import ImagePreprocessor, EdgeDetector
from .parking_space_detector import ParkingSpaceDetector
from .license_plate_recognizer import LicensePlateRecognizer
from .frequency_domain import FrequencyDomainProcessor
from .utils import ImageUtils, PerformanceEvaluator

__all__ = [
    'ImagePreprocessor',
    'EdgeDetector',
    'ParkingSpaceDetector',
    'LicensePlateRecognizer',
    'FrequencyDomainProcessor',
    'ImageUtils',
    'PerformanceEvaluator',
]
