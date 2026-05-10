# -*- coding: utf-8 -*-
"""诊断测试脚本"""
import cv2
import numpy as np
import sys
import traceback

sys.path.insert(0, '.')

print('='*60)
print('停车场图像处理系统 - 诊断测试')
print('='*60)

# 测试基本导入和初始化
print('\n[测试1] 导入模块...')
try:
    from preprocessing import ImagePreprocessor, EdgeDetector
    from parking_space_detector import ParkingSpaceDetector
    from license_plate_recognizer import LicensePlateRecognizer
    from frequency_domain import FrequencyDomainProcessor
    print('  OK - 所有模块导入成功')
except Exception as e:
    print(f'  FAIL - 导入失败: {e}')
    traceback.print_exc()
    sys.exit(1)

# 创建测试图像 (模拟停车场)
print('\n[测试2] 创建测试图像...')
img = np.zeros((400, 600, 3), dtype=np.uint8)
img[:] = (200, 200, 200)  # 灰色背景
for i in range(3):
    x = 50 + i * 180
    cv2.rectangle(img, (x, 80), (x+150, 350), (100, 100, 100), 2)
cv2.imwrite('../test_parking.jpg', img)
print(f'  OK - 测试图像创建: shape={img.shape}')

# 测试预处理
print('\n[测试3] 预处理...')
try:
    preprocessor = ImagePreprocessor()
    prep = preprocessor.preprocess(img)
    print(f'  OK - 预处理结果: shape={prep.shape}, dtype={prep.dtype}')
except Exception as e:
    print(f'  FAIL - 预处理出错: {e}')
    traceback.print_exc()

# 测试停车位检测
print('\n[测试4] 停车位检测...')
detector = ParkingSpaceDetector()
try:
    result = detector.detect(img, prep)
    print(f'  OK - occupied={result["occupied_count"]}, empty={result["empty_count"]}')
    vis = result['visualization']
    print(f'  可视化: shape={vis.shape}, dtype={vis.dtype}')
    cv2.imwrite('../test_parking_result.jpg', vis)
    print('  结果已保存: ../test_parking_result.jpg')
except Exception as e:
    print(f'  FAIL - 停车位检测出错: {e}')
    traceback.print_exc()

# 测试车牌识别
print('\n[测试5] 车牌识别...')
recognizer = LicensePlateRecognizer()
try:
    result = recognizer.recognize(img, prep)
    print(f'  OK - text="{result["plate_text"]}", confidence={result["confidence"]:.2f}')
    print(f'  检测到 {len(result["plates"])} 个候选区域')
    vis = result['visualization']
    cv2.imwrite('../test_plate_result.jpg', vis)
    print('  结果已保存: ../test_plate_result.jpg')
except Exception as e:
    print(f'  FAIL - 车牌识别出错: {e}')
    traceback.print_exc()

# 测试GUI导入
print('\n[测试6] GUI模块导入...')
try:
    from gui import ParkingLotGUI
    print('  OK - GUI模块导入成功')
except Exception as e:
    print(f'  FAIL - GUI导入失败: {e}')
    traceback.print_exc()

print('\n' + '='*60)
print('诊断测试完成')
print('='*60)
