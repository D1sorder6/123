"""
示例图像生成脚本
生成模拟停车场图像用于测试
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import cv2
import numpy as np
from pathlib import Path


def generate_parking_lot_image(filename, num_spaces=5, occupied_indices=None, 
                                lighting='day', has_shadow=False):
    """
    生成模拟停车场图像
    
    Args:
        filename: 输出文件名
        num_spaces: 停车位数量
        occupied_indices: 占用的停车位索引列表
        lighting: 光照条件 ('day', 'night', 'dusk')
        has_shadow: 是否有阴影
    """
    # 图像尺寸
    width, height = 800, 600
    
    # 基础颜色（根据光照条件）
    if lighting == 'day':
        bg_color = (220, 220, 210)  # 亮灰色（路面）
        line_color = (255, 255, 255)  # 白线
        car_colors = [(100, 50, 50), (50, 50, 100), (50, 100, 50), 
                     (100, 100, 50), (80, 80, 80)]
    elif lighting == 'night':
        bg_color = (40, 40, 50)  # 暗色
        line_color = (180, 180, 200)  # 淡白线
        car_colors = [(30, 20, 20), (20, 20, 40), (20, 30, 20),
                     (30, 30, 20), (25, 25, 25)]
    else:  # dusk
        bg_color = (120, 120, 130)
        line_color = (200, 200, 210)
        car_colors = [(60, 40, 40), (40, 40, 60), (40, 50, 40),
                     (60, 60, 40), (50, 50, 50)]
    
    # 创建基础图像
    image = np.ones((height, width, 3), dtype=np.uint8)
    image[:] = bg_color
    
    # 计算停车位尺寸
    margin = 50
    space_width = (width - 2 * margin) // num_spaces
    space_height = 300
    
    # 绘制停车位
    for i in range(num_spaces):
        x1 = margin + i * space_width
        y1 = 150
        x2 = x1 + space_width
        y2 = y1 + space_height
        
        # 绘制停车位线
        line_thickness = 3
        cv2.line(image, (x1, y1), (x1, y2), line_color, line_thickness)
        cv2.line(image, (x2, y1), (x2, y2), line_color, line_thickness)
        cv2.line(image, (x1, y2), (x2, y2), line_color, line_thickness)
        
        # 如果是占用的停车位，绘制车辆
        if occupied_indices and i in occupied_indices:
            car_color = car_colors[i % len(car_colors)]
            
            # 车身（稍微小一点，留出边界）
            car_margin = 10
            cv2.rectangle(image, 
                         (x1 + car_margin, y1 + 20),
                         (x2 - car_margin, y2 - 20),
                         car_color, -1)
            
            # 车顶
            roof_y = y1 + 80
            cv2.rectangle(image,
                         (x1 + car_margin + 10, y1 + 20),
                         (x2 - car_margin - 10, roof_y),
                         tuple(min(c+30, 255) for c in car_color), -1)
            
            # 车窗
            window_color = (200, 200, 220) if lighting == 'day' else (40, 40, 50)
            cv2.rectangle(image,
                         (x1 + car_margin + 20, y1 + 30),
                         (x2 - car_margin - 20, roof_y - 10),
                         window_color, -1)
            
            # 车牌（后部）
            plate_y = y2 - 50
            cv2.rectangle(image,
                         (x1 + car_margin + 30, plate_y),
                         (x1 + car_margin + 90, plate_y + 20),
                         (255, 255, 0), -1)  # 蓝色车牌
            
            # 车牌文字（简化）
            cv2.putText(image, "京A12345",
                       (x1 + car_margin + 35, plate_y + 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1)
    
    # 添加阴影效果
    if has_shadow:
        shadow = np.zeros((height, width), dtype=np.uint8)
        for i in range(num_spaces):
            if occupied_indices and i in occupied_indices:
                x1 = margin + i * space_width + 20
                y1 = 350
                x2 = x1 + space_width - 40
                y2 = y1 + 80
                
                # 绘制阴影形状
                pts = np.array([
                    [x1, y1],
                    [x2, y1],
                    [x2 + 30, y2],
                    [x1 + 30, y2]
                ], np.int32)
                cv2.fillPoly(shadow, [pts], 80)
        
        # 将阴影应用到图像
        for c in range(3):
            image[:, :, c] = np.where(shadow > 0,
                                     (image[:, :, c].astype(np.float32) * 0.7).astype(np.uint8),
                                     image[:, :, c])
    
    # 添加噪点（夜间模式）
    if lighting == 'night':
        noise = np.random.normal(0, 15, image.shape).astype(np.int16)
        image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # 保存图像
    output_dir = Path(__file__).parent.parent / 'images'
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / filename
    
    cv2.imwrite(str(output_path), image)
    print(f"生成图像: {output_path}")
    
    return output_path


def generate_plate_image(filename, plate_text="京A12345", plate_color='blue'):
    """
    生成车牌图像
    
    Args:
        filename: 输出文件名
        plate_text: 车牌号码
        plate_color: 车牌颜色 ('blue', 'yellow', 'green', 'white', 'black')
    """
    # 车牌尺寸比例
    width, height = 440, 140
    
    # 颜色映射
    color_map = {
        'blue': ((200, 0, 0), (255, 255, 255)),  # (背景, 文字)
        'yellow': ((0, 200, 200), (0, 0, 0)),
        'green': ((0, 150, 0), (255, 255, 255)),
        'white': ((240, 240, 240), (0, 0, 0)),
        'black': ((20, 20, 20), (255, 255, 255))
    }
    
    bg_color, text_color = color_map.get(plate_color, color_map['blue'])
    
    # 创建图像
    image = np.ones((height, width, 3), dtype=np.uint8)
    image[:] = bg_color
    
    # 添加边框
    border_thickness = 4
    cv2.rectangle(image, (0, 0), (width-1, height-1), (0, 0, 0), border_thickness)
    
    # 添加文字
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.5
    thickness = 3
    
    # 计算文字位置（居中）
    (text_width, text_height), _ = cv2.getTextSize(plate_text, font, font_scale, thickness)
    x = (width - text_width) // 2
    y = (height + text_height) // 2
    
    cv2.putText(image, plate_text, (x, y), font, font_scale, text_color, thickness)
    
    # 添加一些变形模拟透视效果
    pts1 = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    pts2 = np.float32([[10, 5], [width-10, 0], [width-5, height-5], [5, height-10]])
    
    M = cv2.getPerspectiveTransform(pts1, pts2)
    image = cv2.warpPerspective(image, M, (width, height))
    
    # 保存图像
    output_dir = Path(__file__).parent.parent / 'images'
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / filename
    
    cv2.imwrite(str(output_path), image)
    print(f"生成车牌图像: {output_path}")
    
    return output_path


def generate_complex_scene(filename):
    """生成复杂场景图像（阴影、反光、多车）"""
    width, height = 1000, 700
    
    # 基础路面
    image = np.ones((height, width, 3), dtype=np.uint8) * 200
    
    # 绘制多个停车位
    num_spaces = 6
    margin = 80
    space_width = (width - 2 * margin) // num_spaces
    space_height = 350
    
    # 绘制白色分隔线
    for i in range(num_spaces + 1):
        x = margin + i * space_width
        cv2.line(image, (x, 120), (x, 120 + space_height), (255, 255, 255), 4)
    
    # 绘制水平线
    cv2.line(image, (margin, 120 + space_height), 
             (width - margin, 120 + space_height), (255, 255, 255), 4)
    
    # 绘制车辆（交替停放）
    car_colors = [(100, 60, 60), (60, 60, 120), (60, 120, 60),
                 (120, 120, 60), (80, 80, 80), (100, 80, 60)]
    
    for i in [0, 2, 4]:  # 部分车位有车
        x1 = margin + i * space_width + 15
        y1 = 150
        x2 = x1 + space_width - 30
        y2 = y1 + space_height - 30
        
        # 车身阴影
        shadow_pts = np.array([
            [x1 + 20, y2],
            [x2 + 10, y2],
            [x2 + 30, y2 + 40],
            [x1 + 40, y2 + 40]
        ], np.int32)
        cv2.fillPoly(image, [shadow_pts], (100, 100, 100))
        
        # 车身
        cv2.rectangle(image, (x1, y1), (x2, y2), car_colors[i], -1)
        
        # 车顶高光（模拟反光）
        cv2.rectangle(image, (x1 + 10, y1 + 5), (x2 - 10, y1 + 60), 
                     tuple(min(c+40, 255) for c in car_colors[i]), -1)
        
        # 车窗
        cv2.rectangle(image, (x1 + 20, y1 + 20), (x2 - 20, y1 + 80), (200, 200, 220), -1)
        
        # 车牌
        cv2.rectangle(image, (x1 + 30, y2 - 40), (x1 + 100, y2 - 15), (255, 255, 0), -1)
    
    # 添加树木阴影（不规则形状）
    tree_shadow = np.zeros((height, width), dtype=np.uint8)
    
    # 多个树影
    for _ in range(3):
        cx = np.random.randint(100, width - 100)
        cy = np.random.randint(100, height - 100)
        
        # 创建不规则形状
        num_points = 8
        angles = np.linspace(0, 2*np.pi, num_points, endpoint=False)
        radii = np.random.randint(30, 60, num_points)
        
        pts = []
        for angle, radius in zip(angles, radii):
            x = int(cx + radius * np.cos(angle))
            y = int(cy + radius * np.sin(angle))
            pts.append([x, y])
        
        pts = np.array(pts, np.int32)
        cv2.fillPoly(tree_shadow, [pts], 60)
    
    # 应用树影
    for c in range(3):
        image[:, :, c] = np.where(tree_shadow > 0,
                                 (image[:, :, c] * 0.75).astype(np.uint8),
                                 image[:, :, c])
    
    # 保存图像
    output_dir = Path(__file__).parent.parent / 'images'
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / filename
    
    cv2.imwrite(str(output_path), image)
    print(f"生成复杂场景图像: {output_path}")
    
    return output_path


def main():
    """生成所有示例图像"""
    print("="*60)
    print("生成示例图像")
    print("="*60)
    
    # 白天场景
    print("\n1. 白天场景...")
    generate_parking_lot_image(
        "parking_day.jpg",
        num_spaces=5,
        occupied_indices=[0, 2, 4],
        lighting='day'
    )
    
    # 夜间场景
    print("\n2. 夜间场景...")
    generate_parking_lot_image(
        "parking_night.jpg",
        num_spaces=5,
        occupied_indices=[1, 3],
        lighting='night'
    )
    
    # 黄昏场景
    print("\n3. 黄昏场景...")
    generate_parking_lot_image(
        "parking_dusk.jpg",
        num_spaces=5,
        occupied_indices=[0, 1, 4],
        lighting='dusk'
    )
    
    # 带阴影的白天场景
    print("\n4. 带阴影的白天场景...")
    generate_parking_lot_image(
        "parking_shadow.jpg",
        num_spaces=5,
        occupied_indices=[0, 2, 3],
        lighting='day',
        has_shadow=True
    )
    
    # 复杂场景
    print("\n5. 复杂场景（阴影、反光）...")
    generate_complex_scene("parking_complex.jpg")
    
    # 车牌图像
    print("\n6. 车牌图像...")
    generate_plate_image("plate_blue.jpg", "京A12345", "blue")
    generate_plate_image("plate_yellow.jpg", "沪B67890", "yellow")
    generate_plate_image("plate_green.jpg", "粤C12345D", "green")
    
    print("\n" + "="*60)
    print("示例图像生成完成！")
    print(f"图像保存在: {Path(__file__).parent.parent / 'images'}")
    print("="*60)
    
    print("\n提示: 现在可以运行系统测试这些图像")
    print("  cd src")
    print("  python main.py -i ../images/parking_day.jpg")


if __name__ == '__main__':
    main()
