# 停车场图像处理系统

> 数字图像处理课程项目

## 项目简介

本项目是一个综合性的停车场图像处理系统，实现了停车位检测、车牌识别、频域处理等核心功能。系统采用多种数字图像处理技术，支持复杂场景（阴影、反光、夜间等）的处理，并提供图形交互界面。

## 功能特性

### 核心功能

1. **停车位检测**
   - 自动检测停车位区域
   - 判断停车位占用状态
   - 支持多帧融合提高稳定性
   - 处理遮挡、阴影等复杂情况

2. **车牌识别**
   - 候选车牌区域提取
   - 基于颜色和边缘的检测
   - 透视校正与字符分割
   - 字符识别

3. **频域处理**
   - 多种滤波器实现（理想、Butterworth、高斯）
   - 低通/高通滤波
   - 同态滤波
   - 频域锐化与增强

### 高级功能

- **自适应预处理**: 自动调节参数适应不同场景
- **多帧融合**: 视频处理时提高检测稳定性
- **白天/夜间对比**: 分析不同光照条件下的效果
- **滤波器比较**: 系统比较不同频域滤波器效果
- **图形界面**: 简易交互界面

## 项目结构

```
ParkingLotSystem/
├── src/                          # 源代码目录
│   ├── main.py                   # 主程序入口
│   ├── preprocessing.py          # 图像预处理模块
│   ├── parking_space_detector.py # 停车位检测模块
│   ├── license_plate_recognizer.py # 车牌识别模块
│   ├── frequency_domain.py       # 频域处理模块
│   ├── utils.py                  # 工具函数
│   └── gui.py                    # 图形界面
├── images/                       # 图像样本目录
├── output/                       # 输出结果目录
├── tests/                        # 测试文件
├── requirements.txt              # 依赖包列表
└── README.md                     # 项目说明
```

## 安装说明

### 环境要求
- Python 3.8+
- Windows/Linux/macOS

### 安装步骤

1. 克隆或下载项目
```bash
cd ParkingLotSystem
```

2. 安装依赖
```bash
pip install -r requirements.txt
```

## 使用方法

### 图形界面模式

启动图形界面：
```bash
cd src
python main.py --gui
```

界面操作：
1. 点击"打开图像"加载图片
2. 在左侧选择处理选项
3. 点击工具栏按钮执行处理
4. 查看右侧结果

### 命令行模式

**基本图像处理：**
```bash
# 处理单张图像（全部功能）
python main.py -i parking.jpg

# 仅进行停车位检测
python main.py -i parking.jpg -m parking

# 仅进行车牌识别
python main.py -i parking.jpg -m plate

# 仅进行频域处理
python main.py -i parking.jpg -m frequency

# 启用自动参数调节
python main.py -i parking.jpg -ap
```

**视频处理：**
```bash
# 处理视频
python main.py -v parking.mp4

# 启用多帧融合
python main.py -v parking.mp4 -mf
```

**白天/夜间对比分析：**
```bash
python main.py -d
# 然后根据提示输入白天和夜间图像路径
```

**帮助信息：**
```bash
python main.py --help
```

## 核心算法说明

### 1. 图像预处理流程

```
原始图像 → 降噪（高斯/中值/双边滤波）→ 对比度增强（CLAHE）→ 预处理图像
```

特殊场景处理：
- **夜间图像**: MSRCR低光照增强 + 降噪
- **阴影图像**: 形态学背景估计 + 阴影去除
- **雨雾图像**: 引导滤波雨滴去除

### 2. 停车位检测算法

```
预处理图像 → 边缘检测 → 霍夫变换/轮廓检测 → 停车位区域推断 → 占用状态分类
```

特征提取：
- 边缘密度
- 纹理复杂度
- 颜色变化
- 车辆特征

### 3. 车牌识别算法

```
原始图像 → 颜色检测/边缘检测/MSER → 候选区域提取 → 
透视校正 → 字符分割 → 字符识别 → 车牌号码
```

### 4. 频域处理

```
空间域图像 → DFT → 频谱中心化 → 滤波器处理 → IDFT → 增强图像
```

支持的滤波器：
- 理想低通/高通滤波器
- Butterworth低通/高通滤波器
- 高斯低通/高通滤波器
- 同态滤波器

## 效果展示

### 停车位检测
- 绿色框：空闲停车位
- 红色框：占用停车位
- 显示ID和状态标签

### 车牌识别
- 蓝色/黄色/绿色车牌颜色识别
- 车牌区域边界框
- 识别结果和置信度

### 频域处理
- 幅度谱显示
- 滤波器掩码可视化
- 滤波前后对比

## 参数调节

系统支持自动参数调节，根据图像特征自动调整：

```python
# 自动参数调节示例
system.process_image('parking.jpg', auto_params=True)
```

自动调节依据：
- 平均亮度（判断白天/夜间）
- 标准差（判断对比度）
- 噪声水平（选择合适的滤波器）

## 扩展开发

### 添加新的滤波器

在 `frequency_domain.py` 中添加：

```python
def _custom_filter(self, rows, cols, crow, ccol, cutoff, order):
    """自定义滤波器"""
    mask = np.zeros((rows, cols), np.float32)
    # 实现滤波逻辑
    return mask
```

### 添加新的边缘检测方法

在 `preprocessing.py` 的 `EdgeDetector` 类中添加：

```python
def custom_edge(self, image, **kwargs):
    """自定义边缘检测"""
    # 实现检测逻辑
    return edges
```

## 性能评估

系统内置性能评估模块，可以计算：
- 停车位检测准确率、精确率、召回率、F1分数
- 车牌识别准确率
- 处理时间统计

```python
from utils import PerformanceEvaluator

evaluator = PerformanceEvaluator()
# 进行评估...
evaluator.print_report()
```

## 常见问题

**Q: 如何添加自定义停车位区域？**
A: 在 `parking_space_detector.py` 中修改 `_get_default_spaces` 方法，或在自动检测后手动调整。

**Q: 如何提高车牌识别准确率？**
A: 可以：
1. 训练专用的字符识别模型
2. 增加预处理步骤
3. 使用深度学习模型替代传统方法

**Q: 支持视频实时处理吗？**
A: 支持视频文件处理，实时处理取决于硬件性能。可以使用 `-mf` 参数启用多帧融合提高稳定性。

**Q: 如何调整滤波器截止频率？**
A: 在GUI中调节"截止频率"滑块，或在命令行中使用 `--cutoff` 参数。

## 技术栈

- **OpenCV**: 图像处理核心库
- **NumPy**: 数值计算
- **SciPy**: 频域分析（FFT）
- **Matplotlib**: 可视化
- **Tkinter**: 图形界面

## 许可证

本项目为教学用途，遵循学术诚信原则。

## 致谢

感谢数字图像处理课程组的指导和支持。

---

**项目版本**: v1.0  
**最后更新**: 2024年
