"""
系统测试脚本
测试停车场图像处理系统的各项功能
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import cv2
import numpy as np
import unittest
from preprocessing import ImagePreprocessor, EdgeDetector
from parking_space_detector import ParkingSpaceDetector
from license_plate_recognizer import LicensePlateRecognizer
from frequency_domain import FrequencyDomainProcessor
from utils import ImageUtils, PerformanceEvaluator


class TestImagePreprocessor(unittest.TestCase):
    """测试图像预处理模块"""
    
    def setUp(self):
        """测试前准备"""
        self.preprocessor = ImagePreprocessor()
        # 创建测试图像
        self.test_image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
    
    def test_grayscale(self):
        """测试灰度化"""
        gray = self.preprocessor.grayscale(self.test_image)
        self.assertEqual(len(gray.shape), 2)
        self.assertEqual(gray.shape, (100, 100))
    
    def test_noise_reduction(self):
        """测试降噪"""
        methods = ['gaussian', 'median', 'bilateral']
        for method in methods:
            result = self.preprocessor.reduce_noise(self.test_image, method=method)
            self.assertEqual(result.shape, self.test_image.shape)
    
    def test_contrast_enhancement(self):
        """测试对比度增强"""
        methods = ['clahe', 'histeq', 'gamma']
        for method in methods:
            result = self.preprocessor.enhance_contrast(self.test_image, method=method)
            self.assertEqual(result.shape, self.test_image.shape)
    
    def test_low_light_enhancement(self):
        """测试低光照增强"""
        result = self.preprocessor.enhance_low_light(self.test_image, method='gamma')
        self.assertEqual(result.shape, self.test_image.shape)


class TestEdgeDetector(unittest.TestCase):
    """测试边缘检测模块"""
    
    def setUp(self):
        """测试前准备"""
        self.detector = EdgeDetector()
        self.test_image = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
    
    def test_canny(self):
        """测试Canny边缘检测"""
        edges = self.detector.canny(self.test_image)
        self.assertEqual(edges.shape, (100, 100))
    
    def test_sobel(self):
        """测试Sobel边缘检测"""
        edges = self.detector.sobel(self.test_image)
        self.assertEqual(edges.shape, (100, 100))
    
    def test_laplacian(self):
        """测试Laplacian边缘检测"""
        edges = self.detector.laplacian(self.test_image)
        self.assertEqual(edges.shape, (100, 100))
    
    def test_all_methods(self):
        """测试所有边缘检测方法"""
        methods = ['canny', 'sobel', 'laplacian', 'prewitt', 'roberts', 'scharr']
        for method in methods:
            edges = self.detector.detect(self.test_image, method=method)
            self.assertEqual(edges.shape, (100, 100))


class TestParkingSpaceDetector(unittest.TestCase):
    """测试停车位检测模块"""
    
    def setUp(self):
        """测试前准备"""
        self.detector = ParkingSpaceDetector()
        # 创建模拟停车场图像
        self.test_image = np.ones((400, 600, 3), dtype=np.uint8) * 200
        # 绘制停车位线条
        cv2.line(self.test_image, (100, 100), (100, 300), (0, 0, 0), 3)
        cv2.line(self.test_image, (250, 100), (250, 300), (0, 0, 0), 3)
        cv2.line(self.test_image, (400, 100), (400, 300), (0, 0, 0), 3)
        cv2.line(self.test_image, (100, 300), (400, 300), (0, 0, 0), 3)
    
    def test_detect_spaces(self):
        """测试停车位检测"""
        gray = cv2.cvtColor(self.test_image, cv2.COLOR_BGR2GRAY)
        spaces = self.detector._detect_parking_spaces(gray)
        # 应该检测到一些区域
        self.assertIsInstance(spaces, list)
    
    def test_default_spaces(self):
        """测试默认停车位生成"""
        spaces = self.detector._get_default_spaces(self.test_image.shape)
        self.assertGreater(len(spaces), 0)
    
    def test_multi_frame_fusion(self):
        """测试多帧融合"""
        # 创建模拟结果
        frame_buffer = [self.test_image] * 5
        results_buffer = [{'spaces': [{'occupied': False}]}] * 5
        
        fused = self.detector.multi_frame_fusion(frame_buffer, results_buffer)
        self.assertIsNotNone(fused)


class TestLicensePlateRecognizer(unittest.TestCase):
    """测试车牌识别模块"""
    
    def setUp(self):
        """测试前准备"""
        self.recognizer = LicensePlateRecognizer()
        # 创建测试图像
        self.test_image = np.ones((200, 300, 3), dtype=np.uint8) * 255
        # 绘制蓝色矩形模拟车牌
        cv2.rectangle(self.test_image, (50, 80), (250, 140), (255, 0, 0), -1)
    
    def test_color_detection(self):
        """测试颜色检测"""
        hsv = cv2.cvtColor(self.test_image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, 
                          self.recognizer.color_ranges['blue']['lower'],
                          self.recognizer.color_ranges['blue']['upper'])
        # 应该检测到蓝色区域
        self.assertGreater(np.sum(mask > 0), 0)
    
    def test_validate_plate(self):
        """测试车牌区域验证"""
        # 创建模拟轮廓
        contour = np.array([[50, 80], [250, 80], [250, 140], [50, 140]])
        region = self.recognizer._validate_and_extract(self.test_image, contour, 'blue')
        self.assertIsNotNone(region)


class TestFrequencyDomainProcessor(unittest.TestCase):
    """测试频域处理模块"""
    
    def setUp(self):
        """测试前准备"""
        self.processor = FrequencyDomainProcessor()
        # 创建测试图像
        self.test_image = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
    
    def test_dft(self):
        """测试离散傅里叶变换"""
        dft, spectrum = self.processor._compute_dft(self.test_image)
        self.assertEqual(dft.shape[:2], self.test_image.shape)
        self.assertEqual(spectrum.shape, self.test_image.shape)
    
    def test_filters(self):
        """测试各种滤波器"""
        dft, _ = self.processor._compute_dft(self.test_image)
        
        filter_types = [
            'ideal_lowpass', 'ideal_highpass',
            'butterworth_lowpass', 'butterworth_highpass',
            'gaussian_lowpass', 'gaussian_highpass'
        ]
        
        for filter_type in filter_types:
            filtered_dft, mask = self.processor.apply_filter(
                dft, filter_type, cutoff=30
            )
            self.assertEqual(filtered_dft.shape, dft.shape)
            self.assertEqual(mask.shape, self.test_image.shape)
    
    def test_idft(self):
        """测试逆离散傅里叶变换"""
        dft, _ = self.processor._compute_dft(self.test_image)
        result = self.processor._compute_idft(dft)
        self.assertEqual(result.shape, self.test_image.shape)


class TestImageUtils(unittest.TestCase):
    """测试图像工具类"""
    
    def test_resize(self):
        """测试图像缩放"""
        image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        resized = ImageUtils.resize_image(image, max_size=50)
        self.assertLessEqual(max(resized.shape[:2]), 50)
    
    def test_compute_iou(self):
        """测试IoU计算"""
        box1 = (0, 0, 10, 10)
        box2 = (5, 5, 15, 15)
        iou = ImageUtils.compute_iou(box1, box2)
        self.assertGreater(iou, 0)
        self.assertLessEqual(iou, 1)
    
    def test_histogram(self):
        """测试直方图计算"""
        image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        hist = ImageUtils.compute_histogram(image)
        self.assertEqual(len(hist), 256)


class TestPerformanceEvaluator(unittest.TestCase):
    """测试性能评估类"""
    
    def setUp(self):
        """测试前准备"""
        self.evaluator = PerformanceEvaluator()
    
    def test_parking_evaluation(self):
        """测试停车位检测评估"""
        predicted = [(0, True, (0, 0, 10, 10)), (1, False, (10, 0, 20, 10))]
        ground_truth = [(0, True, (0, 0, 10, 10)), (1, False, (10, 0, 20, 10))]
        
        self.evaluator.evaluate_parking_detection(predicted, ground_truth)
        
        metrics = self.evaluator.compute_metrics()
        self.assertIn('parking_detection', metrics)
        self.assertEqual(metrics['parking_detection']['tp'], 1)
    
    def test_plate_evaluation(self):
        """测试车牌识别评估"""
        self.evaluator.evaluate_plate_recognition("京A12345", "京A12345")
        self.evaluator.evaluate_plate_recognition("京A12345", "京B12345")
        
        metrics = self.evaluator.compute_metrics()
        self.assertIn('plate_recognition', metrics)
        self.assertEqual(metrics['plate_recognition']['correct'], 1)
        self.assertEqual(metrics['plate_recognition']['total'], 2)


def run_tests():
    """运行所有测试"""
    # 创建测试套件
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # 添加测试类
    suite.addTests(loader.loadTestsFromTestCase(TestImagePreprocessor))
    suite.addTests(loader.loadTestsFromTestCase(TestEdgeDetector))
    suite.addTests(loader.loadTestsFromTestCase(TestParkingSpaceDetector))
    suite.addTests(loader.loadTestsFromTestCase(TestLicensePlateRecognizer))
    suite.addTests(loader.loadTestsFromTestCase(TestFrequencyDomainProcessor))
    suite.addTests(loader.loadTestsFromTestCase(TestImageUtils))
    suite.addTests(loader.loadTestsFromTestCase(TestPerformanceEvaluator))
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    print("="*60)
    print("停车场图像处理系统 - 单元测试")
    print("="*60)
    
    success = run_tests()
    
    if success:
        print("\n✓ 所有测试通过！")
        sys.exit(0)
    else:
        print("\n✗ 部分测试失败")
        sys.exit(1)
