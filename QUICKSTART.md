# 快速开始指南

## 系统要求

- Windows 10/11, Linux, 或 macOS
- Python 3.8 或更高版本
- 至少 4GB RAM
- 可选: 支持OpenCL的显卡（加速处理）

## 安装步骤

### 1. 解压项目文件

将项目解压到任意目录，例如:
```
C:\ParkingLotSystem\
```

### 2. 安装Python依赖

**Windows:**
```cmd
cd ParkingLotSystem
pip install -r requirements.txt
```

**Linux/Mac:**
```bash
cd ParkingLotSystem
pip3 install -r requirements.txt
```

如果遇到安装问题，可以尝试:
```bash
pip install --upgrade pip
pip install -r requirements.txt --user
```

## 快速启动

### 方法一: 使用启动脚本 (Windows)

双击运行 `run.bat`，按提示选择操作:
```
1. 启动图形界面
2. 处理白天场景图像
3. 处理夜间场景图像
4. 处理复杂场景图像
5. 白天/夜间对比分析
6. 运行单元测试
```

### 方法二: 命令行启动

**启动图形界面:**
```cmd
cd src
python main.py --gui
```

**处理图像:**
```cmd
cd src

# 处理单张图像（全部功能）
python main.py -i parking.jpg

# 仅停车位检测
python main.py -i parking.jpg -m parking

# 仅车牌识别
python main.py -i parking.jpg -m plate

# 仅频域处理
python main.py -i parking.jpg -m frequency

# 启用自动参数调节
python main.py -i parking.jpg -ap
```

**处理视频:**
```cmd
cd src
python main.py -v parking_video.mp4

# 启用多帧融合
python main.py -v parking_video.mp4 -mf
```

**白天/夜间对比:**
```cmd
cd src
python main.py -d
# 然后按提示输入图像路径
```

## 使用示例图像测试

如果没有实际停车场图像，可以生成示例图像进行测试:

```cmd
python tests\generate_sample_images.py
```

这会生成以下图像到 `images/` 目录:
- `parking_day.jpg` - 白天场景
- `parking_night.jpg` - 夜间场景
- `parking_dusk.jpg` - 黄昏场景
- `parking_shadow.jpg` - 带阴影场景
- `parking_complex.jpg` - 复杂场景
- `plate_*.jpg` - 车牌图像

然后可以测试:
```cmd
cd src
python main.py -i ..\images\parking_day.jpg -ap
```

## 图形界面使用

1. 启动图形界面后，点击"打开图像"加载图片
2. 在左侧选择处理选项:
   - 预处理方法: standard, night, shadow, rainy
   - 边缘检测方法: canny, sobel, laplacian, prewitt, scharr
   - 频域滤波器: 多种低通/高通滤波器
3. 点击工具栏按钮执行处理
4. 查看右侧结果和统计信息

## 常见问题

**Q: 提示 "No module named 'cv2'"**
```bash
pip install opencv-python
```

**Q: 图形界面无法启动**
确保已安装tkinter（Python标准库，通常已包含）

**Q: 中文显示为方块**
系统缺少中文字体，不影响功能使用

**Q: 处理速度慢**
- 可以调整图像大小
- 使用更简单的处理方法
- 关闭自动参数调节

**Q: 检测结果不准确**
- 尝试启用自动参数调节 (-ap)
- 手动选择合适的预处理方法
- 调整滤波器截止频率

## 项目结构说明

```
ParkingLotSystem/
├── src/                    # 源代码
│   ├── main.py            # 主程序
│   ├── preprocessing.py   # 预处理模块
│   ├── parking_space_detector.py  # 停车位检测
│   ├── license_plate_recognizer.py # 车牌识别
│   ├── frequency_domain.py # 频域处理
│   ├── utils.py           # 工具函数
│   └── gui.py             # 图形界面
├── images/                 # 图像样本
├── output/                 # 输出结果
├── tests/                  # 测试文件
├── run.bat                # Windows启动脚本
├── requirements.txt       # 依赖列表
└── README.md              # 详细说明
```

## 命令行参数速查

| 参数 | 说明 | 示例 |
|------|------|------|
| `-i` | 输入图像 | `-i parking.jpg` |
| `-v` | 输入视频 | `-v video.mp4` |
| `-m` | 处理模式 | `-m parking` |
| `-o` | 输出目录 | `-o ./results` |
| `-ap` | 自动参数 | `-ap` |
| `-mf` | 多帧融合 | `-mf` |
| `-d` | 白天/夜间对比 | `-d` |
| `-g` | 图形界面 | `-g` |

处理模式选项:
- `parking` - 仅停车位检测
- `plate` - 仅车牌识别
- `frequency` - 仅频域处理
- `all` - 全部处理

## 性能优化建议

1. **降低图像分辨率** - 大图像处理较慢
2. **选择合适的预处理方法** - 夜间场景用'night'模式
3. **禁用不必要的功能** - 如不需要车牌识别可不加载该模块
4. **使用多帧融合** - 视频处理时提高稳定性

## 获取更多帮助

- 查看完整文档: `README.md`
- 运行测试: `python tests\test_system.py`
- 生成示例图像: `python tests\generate_sample_images.py`

## 联系方式

如有问题，请联系课程组。

---

**提示**: 首次使用前建议运行测试脚本确保环境正常:
```cmd
python tests\test_system.py
```
