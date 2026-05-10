# -*- coding: utf-8 -*-
"""
图形用户界面模块
实现简易交互界面
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
from pathlib import Path
import threading

# 导入处理模块
from preprocessing import ImagePreprocessor, EdgeDetector
from parking_space_detector import ParkingSpaceDetector
from license_plate_recognizer import LicensePlateRecognizer
from frequency_domain import FrequencyDomainProcessor
from utils import ImageUtils, PerformanceEvaluator


class ParkingLotGUI:
    """停车场图像处理系统GUI"""
    
    def __init__(self):
        """初始化GUI"""
        self.root = tk.Tk()
        self.root.title("停车场图像处理系统 v1.0")
        self.root.geometry("1400x900")
        
        # 初始化处理模块
        self.preprocessor = ImagePreprocessor()
        self.parking_detector = ParkingSpaceDetector()
        self.plate_recognizer = LicensePlateRecognizer()
        self.freq_processor = FrequencyDomainProcessor()
        self.evaluator = PerformanceEvaluator()
        
        # 当前图像
        self.current_image = None
        self.processed_image = None
        
        # 创建界面
        self._create_menu()
        self._create_main_layout()
        
        print("系统启动完成")
    
    def _create_menu(self):
        """创建菜单栏"""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # 文件菜单
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="文件", menu=file_menu)
        file_menu.add_command(label="打开图像", command=self._open_image)
        file_menu.add_command(label="打开视频", command=self._open_video)
        file_menu.add_separator()
        file_menu.add_command(label="保存结果", command=self._save_result)
        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self.root.quit)
        
        # 处理菜单
        process_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="处理", menu=process_menu)
        process_menu.add_command(label="预处理", command=self._run_preprocessing)
        process_menu.add_command(label="边缘检测", command=self._run_edge_detection)
        process_menu.add_command(label="停车位检测", command=self._run_parking_detection)
        process_menu.add_command(label="车牌识别", command=self._run_plate_recognition)
        process_menu.add_command(label="频域处理", command=self._run_frequency_processing)
        process_menu.add_separator()
        process_menu.add_command(label="全部处理", command=self._run_all_processing)
        
        # 分析菜单
        analysis_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="分析", menu=analysis_menu)
        analysis_menu.add_command(label="白天/夜间对比", command=self._run_day_night_comparison)
        analysis_menu.add_command(label="滤波器比较", command=self._run_filter_comparison)
        analysis_menu.add_command(label="边缘检测比较", command=self._run_edge_comparison)
        
        # 帮助菜单
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="帮助", menu=help_menu)
        help_menu.add_command(label="使用说明", command=self._show_help)
        help_menu.add_command(label="关于", command=self._show_about)
    
    def _create_main_layout(self):
        """创建主界面布局"""
        # 主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 配置网格权重
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # 工具栏
        toolbar = ttk.Frame(main_frame)
        toolbar.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        ttk.Button(toolbar, text="打开图像", command=self._open_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(toolbar, text="保存结果", command=self._save_result).pack(side=tk.LEFT, padx=5)
        ttk.Separator(toolbar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)
        ttk.Button(toolbar, text="全部处理", command=self._run_all_processing).pack(side=tk.LEFT, padx=5)
        
        # 图像显示区域
        image_frame = ttk.LabelFrame(main_frame, text="图像显示", padding="5")
        image_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)
        
        # 原始图像
        ttk.Label(image_frame, text="原始图像").grid(row=0, column=0, padx=5)
        self.original_canvas = tk.Canvas(image_frame, width=600, height=400, bg='gray')
        self.original_canvas.grid(row=1, column=0, padx=5, pady=5)
        
        # 处理结果
        ttk.Label(image_frame, text="处理结果").grid(row=0, column=1, padx=5)
        self.result_canvas = tk.Canvas(image_frame, width=600, height=400, bg='gray')
        self.result_canvas.grid(row=1, column=1, padx=5, pady=5)
        
        # 控制面板
        control_frame = ttk.LabelFrame(main_frame, text="控制面板", padding="5")
        control_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        # 处理模式选择
        ttk.Label(control_frame, text="处理模式:").grid(row=0, column=0, padx=5)
        self.mode_var = tk.StringVar(value='all')
        modes = [('全部', 'all'), ('停车位', 'parking'), ('车牌', 'plate'), ('频域', 'frequency')]
        for i, (text, value) in enumerate(modes):
            ttk.Radiobutton(control_frame, text=text, variable=self.mode_var, 
                           value=value).grid(row=0, column=i+1, padx=5)
        
        # 参数设置
        ttk.Label(control_frame, text="参数设置:").grid(row=1, column=0, padx=5, pady=5)
        
        ttk.Label(control_frame, text="滤波器截止频率:").grid(row=1, column=1, padx=5)
        self.cutoff_var = tk.IntVar(value=30)
        ttk.Scale(control_frame, from_=10, to=100, variable=self.cutoff_var,
                 orient=tk.HORIZONTAL, length=150).grid(row=1, column=2, padx=5)
        
        ttk.Label(control_frame, text="Canny阈值:").grid(row=1, column=3, padx=5)
        self.canny_var = tk.IntVar(value=50)
        ttk.Scale(control_frame, from_=10, to=150, variable=self.canny_var,
                 orient=tk.HORIZONTAL, length=150).grid(row=1, column=4, padx=5)
        
        # 选项
        self.auto_params_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(control_frame, text="自动参数调节", 
                       variable=self.auto_params_var).grid(row=2, column=0, columnspan=2, padx=5)
        
        self.multi_frame_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(control_frame, text="多帧融合", 
                       variable=self.multi_frame_var).grid(row=2, column=2, columnspan=2, padx=5)
        
        # 日志显示
        log_frame = ttk.LabelFrame(main_frame, text="处理日志", padding="5")
        log_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        self.log_text = tk.Text(log_frame, height=5, width=100)
        self.log_text.grid(row=0, column=0, sticky=(tk.W, tk.E))
        
        scrollbar = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        self.log_text.config(yscrollcommand=scrollbar.set)
    
    def _log(self, message):
        """添加日志"""
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
    
    def _open_image(self):
        """打开图像文件"""
        file_path = filedialog.askopenfilename(
            title="选择图像文件",
            filetypes=[
                ("图像文件", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                ("所有文件", "*.*")
            ]
        )
        
        if file_path:
            self.current_image = cv2.imread(file_path)
            if self.current_image is not None:
                self._display_image(self.current_image, self.original_canvas)
                self._log(f"已加载图像: {file_path}")
            else:
                messagebox.showerror("错误", "无法读取图像文件")
    
    def _open_video(self):
        """打开视频文件"""
        file_path = filedialog.askopenfilename(
            title="选择视频文件",
            filetypes=[
                ("视频文件", "*.mp4 *.avi *.mov *.mkv"),
                ("所有文件", "*.*")
            ]
        )
        
        if file_path:
            self._log(f"已加载视频: {file_path}")
            messagebox.showinfo("提示", "视频处理功能开发中...")
    
    def _save_result(self):
        """保存处理结果"""
        if self.processed_image is None:
            messagebox.showwarning("警告", "没有可保存的结果")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="保存结果",
            defaultextension=".jpg",
            filetypes=[
                ("JPEG图像", "*.jpg"),
                ("PNG图像", "*.png"),
                ("所有文件", "*.*")
            ]
        )
        
        if file_path:
            cv2.imwrite(file_path, self.processed_image)
            self._log(f"结果已保存: {file_path}")
    
    def _display_image(self, image, canvas):
        """在Canvas上显示图像"""
        # 调整图像大小
        canvas_width = canvas.winfo_width()
        canvas_height = canvas.winfo_height()
        
        if canvas_width < 10:
            canvas_width = 600
            canvas_height = 400
        
        h, w = image.shape[:2]
        scale = min(canvas_width / w, canvas_height / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        resized = cv2.resize(image, (new_w, new_h))
        
        # 转换为RGB
        if len(resized.shape) == 3:
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        else:
            rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
        
        # 转换为Tkinter格式
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        
        canvas.imgtk = imgtk
        canvas.delete("all")
        canvas.create_image(canvas_width // 2, canvas_height // 2, image=imgtk)
    
    def _run_preprocessing(self):
        """运行预处理"""
        if self.current_image is None:
            messagebox.showwarning("警告", "请先加载图像")
            return
        
        self._log("正在执行预处理...")
        
        result = self.preprocessor.preprocess(
            self.current_image,
            auto_params=self.auto_params_var.get()
        )
        
        self.processed_image = result
        self._display_image(result, self.result_canvas)
        self._log("预处理完成")
    
    def _run_edge_detection(self):
        """运行边缘检测"""
        if self.current_image is None:
            messagebox.showwarning("警告", "请先加载图像")
            return
        
        self._log("正在执行边缘检测...")
        
        edge_detector = EdgeDetector()
        threshold = self.canny_var.get()
        
        edges = edge_detector.canny(
            self.current_image,
            low_threshold=threshold,
            high_threshold=threshold * 3
        )
        
        self.processed_image = edges
        self._display_image(edges, self.result_canvas)
        self._log("边缘检测完成")
    
    def _run_parking_detection(self):
        """运行停车位检测"""
        if self.current_image is None:
            messagebox.showwarning("警告", "请先加载图像")
            return
        
        try:
            self._log("正在执行停车位检测...")
            
            # 先预处理
            preprocessed = self.preprocessor.preprocess(self.current_image)
            
            # 停车位检测
            result = self.parking_detector.detect(self.current_image, preprocessed)
            
            self.processed_image = result['visualization']
            self._display_image(result['visualization'], self.result_canvas)
            self._log(f"停车位检测完成 - 占用: {result['occupied_count']}, 空闲: {result['empty_count']}")
        except Exception as e:
            import traceback
            error_msg = f"停车位检测出错: {e}"
            self._log(error_msg)
            self._log(traceback.format_exc())
            messagebox.showerror("错误", error_msg)
    
    def _run_plate_recognition(self):
        """运行车牌识别"""
        if self.current_image is None:
            messagebox.showwarning("警告", "请先加载图像")
            return
        
        try:
            self._log("正在执行车牌识别...")
            
            # 先预处理
            preprocessed = self.preprocessor.preprocess(self.current_image)
            
            # 车牌识别
            result = self.plate_recognizer.recognize(self.current_image, preprocessed)
            
            self.processed_image = result['visualization']
            self._display_image(result['visualization'], self.result_canvas)
            plate_text = result.get('plate_text', '未识别')
            if not plate_text or all(c == '?' for c in str(plate_text)):
                plate_text = '未检测到车牌'
            self._log(f"车牌识别完成 - 结果: {plate_text}")
        except Exception as e:
            import traceback
            error_msg = f"车牌识别出错: {e}"
            self._log(error_msg)
            self._log(traceback.format_exc())
            messagebox.showerror("错误", error_msg)
    
    def _run_frequency_processing(self):
        """运行频域处理"""
        if self.current_image is None:
            messagebox.showwarning("警告", "请先加载图像")
            return
        
        self._log("正在执行频域处理...")
        
        cutoff = self.cutoff_var.get()
        
        result = self.freq_processor.process(
            self.current_image,
            filter_type='butterworth_lowpass',
            cutoff=cutoff
        )
        
        self.processed_image = result['filtered_image']
        self._display_image(result['filtered_image'], self.result_canvas)
        self._log("频域处理完成")
    
    def _run_all_processing(self):
        """运行全部处理"""
        if self.current_image is None:
            messagebox.showwarning("警告", "请先加载图像")
            return
        
        self._log("正在执行全部处理...")
        
        # 预处理
        preprocessed = self.preprocessor.preprocess(
            self.current_image,
            auto_params=self.auto_params_var.get()
        )
        
        # 停车位检测
        parking_result = self.parking_detector.detect(self.current_image, preprocessed)
        
        # 车牌识别
        plate_result = self.plate_recognizer.recognize(self.current_image, preprocessed)
        
        # 组合结果
        vis = parking_result['visualization'].copy()
        
        # 显示车牌识别结果
        if plate_result['plate_text']:
            cv2.putText(vis, f"车牌: {plate_result['plate_text']}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        
        self.processed_image = vis
        self._display_image(vis, self.result_canvas)
        self._log(f"全部处理完成 - 停车位: {parking_result['occupied_count']}/{parking_result['occupied_count']+parking_result['empty_count']}, 车牌: {plate_result['plate_text']}")
    
    def _run_day_night_comparison(self):
        """运行白天/夜间对比"""
        self._log("白天/夜间对比功能开发中...")
        messagebox.showinfo("提示", "请使用命令行模式运行白天/夜间对比分析")
    
    def _run_filter_comparison(self):
        """运行滤波器比较"""
        if self.current_image is None:
            messagebox.showwarning("警告", "请先加载图像")
            return
        
        self._log("正在执行滤波器比较...")
        
        cutoff = self.cutoff_var.get()
        
        comparison = self.freq_processor.compare_filters(
            self.current_image,
            cutoff=cutoff
        )
        
        self._log("滤波器比较完成")
        messagebox.showinfo("提示", "滤波器比较结果已生成，请查看控制台输出")
    
    def _run_edge_comparison(self):
        """运行边缘检测比较"""
        if self.current_image is None:
            messagebox.showwarning("警告", "请先加载图像")
            return
        
        self._log("正在执行边缘检测比较...")
        
        edge_detector = EdgeDetector()
        comparison = edge_detector.compare_methods(self.current_image)
        
        self._log("边缘检测比较完成")
        messagebox.showinfo("提示", "边缘检测比较结果已生成")
    
    def _show_help(self):
        """显示帮助"""
        help_text = """
停车场图像处理系统 使用说明

1. 文件操作
   - 点击"打开图像"加载待处理的图像
   - 支持 JPG, PNG, BMP 等格式

2. 处理功能
   - 预处理: 图像增强、去噪
   - 边缘检测: Canny等边缘检测算法
   - 停车位检测: 检测停车位占用情况
   - 车牌识别: 识别车牌号码
   - 频域处理: 频域滤波增强

3. 参数设置
   - 可调节滤波器截止频率
   - 可调节边缘检测阈值
   - 可启用自动参数调节

4. 快捷键
   - Ctrl+O: 打开图像
   - Ctrl+S: 保存结果
   - Ctrl+Q: 退出程序
        """
        
        messagebox.showinfo("使用说明", help_text)
    
    def _show_about(self):
        """显示关于"""
        about_text = """
停车场图像处理系统 v1.0

数字图像处理课程项目

功能:
- 停车位区域分析与占用判断
- 候选车牌区域提取与识别
- 频域增强与滤波
- 多帧融合与复杂场景处理
- 交互式界面

作者: A同学 & B同学
日期: 2026年5月
        """
        
        messagebox.showinfo("关于", about_text)
    
    def run(self):
        """运行GUI"""
        self.root.mainloop()


if __name__ == '__main__':
    app = ParkingLotGUI()
    app.run()
