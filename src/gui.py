# -*- coding: utf-8 -*-
"""
å¾å½¢ç¨æ·çé¢æ¨¡å
å®ç°ç®æäº¤äºçé"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
from pathlib import Path
import threading

# å¯¼å¥å¤çæ¨¡å
from preprocessing import ImagePreprocessor, EdgeDetector
from parking_space_detector import ParkingSpaceDetector
from license_plate_recognizer import LicensePlateRecognizer
from frequency_domain import FrequencyDomainProcessor
from utils import ImageUtils, Logger


class ParkingLotGUI:
    """åè½¦åºå¾åå¤çç³»ç»GUI"""
    
    def __init__(self):
        """åå§åGUI"""
        self.root = tk.Tk()
        self.root.title("åè½¦åºå¾åå¤çç³»ç»v1.0")
        self.root.geometry("1400x900")
        
        # åå§åå¤çæ¨¡å        self.preprocessor = ImagePreprocessor()
        self.parking_detector = ParkingSpaceDetector()
        self.plate_recognizer = LicensePlateRecognizer()
        self.freq_processor = FrequencyDomainProcessor()
        self.logger = Logger()
        
        # å½åå¾å
        self.current_image = None
        self.processed_image = None
        
        # åå»ºçé¢
        self._create_menu()
        self._create_main_layout()
        
        self.logger.info("ç³»ç»å¯å¨å®æ")
    
    def _create_menu(self):
        """åå»ºèåæ ""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # æä»¶èå
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="æä»¶", menu=file_menu)
        file_menu.add_command(label="æå¼å¾å", command=self._open_image)
        file_menu.add_command(label="æå¼è§é¢", command=self._open_video)
        file_menu.add_separator()
        file_menu.add_command(label="ä¿å­ç»æ", command=self._save_result)
        file_menu.add_separator()
        file_menu.add_command(label="éå, command=self.root.quit)
        
        # å¤çèå
        process_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="å¤ç", menu=process_menu)
        process_menu.add_command(label="é¢å¤ç, command=self._run_preprocessing)
        process_menu.add_command(label="è¾¹ç¼æ£æµ, command=self._run_edge_detection)
        process_menu.add_command(label="åè½¦ä½æ£æµ, command=self._run_parking_detection)
        process_menu.add_command(label="è½¦çè¯å«", command=self._run_plate_recognition)
        process_menu.add_command(label="é¢åå¤ç", command=self._run_frequency_processing)
        process_menu.add_separator()
        process_menu.add_command(label="å¨é¨å¤ç", command=self._run_all_processing)
        
        # åæèå
        analysis_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="åæ", menu=analysis_menu)
        analysis_menu.add_command(label="ç½å¤©/å¤é´å¯¹æ¯", command=self._run_day_night_comparison)
        analysis_menu.add_command(label="æ»¤æ³¢å¨æ¯è¾, command=self._run_filter_comparison)
        analysis_menu.add_command(label="è¾¹ç¼æ£æµæ¯è¾, command=self._run_edge_comparison)
        
        # å¸®å©èå
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="å¸®å©", menu=help_menu)
        help_menu.add_command(label="ä½¿ç¨è¯´æ", command=self._show_help)
        help_menu.add_command(label="å³äº", command=self._show_about)
    
    def _create_main_layout(self):
        """åå»ºä¸»çé¢å¸å±"""
        # ä¸»æ¡æ        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # éç½®ç½æ ¼æé
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # å·¥å·æ         toolbar = ttk.Frame(main_frame)
        toolbar.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        ttk.Button(toolbar, text="æå¼å¾å", command=self._open_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(toolbar, text="ä¿å­ç»æ", command=self._save_result).pack(side=tk.LEFT, padx=5)
        ttk.Separator(toolbar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)
        ttk.Button(toolbar, text="åè½¦ä½æ£æµ, command=self._run_parking_detection).pack(side=tk.LEFT, padx=5)
        ttk.Button(toolbar, text="è½¦çè¯å«", command=self._run_plate_recognition).pack(side=tk.LEFT, padx=5)
        ttk.Button(toolbar, text="é¢åå¤ç", command=self._run_frequency_processing).pack(side=tk.LEFT, padx=5)
        
        # å·¦ä¾§é¢æ¿ - æ§å¶éé¡¹
        left_panel = ttk.LabelFrame(main_frame, text="å¤çéé¡¹", padding="10")
        left_panel.grid(row=1, column=0, sticky=(tk.N, tk.S, tk.W), padx=5, pady=5)
        
        # é¢å¤çéé¡¹
        ttk.Label(left_panel, text="é¢å¤çæ¹æ³").pack(anchor=tk.W, pady=2)
        self.preprocess_var = tk.StringVar(value='standard')
        preprocess_combo = ttk.Combobox(left_panel, textvariable=self.preprocess_var,
                                       values=['standard', 'night', 'shadow', 'rainy'])
        preprocess_combo.pack(fill=tk.X, pady=2)
        
        # èªå¨åæ°è°è
        self.auto_params_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(left_panel, text="èªå¨åæ°è°è", 
                       variable=self.auto_params_var).pack(anchor=tk.W, pady=5)
        
        # è¾¹ç¼æ£æµéé¡¹
        ttk.Label(left_panel, text="è¾¹ç¼æ£æµæ¹æ³").pack(anchor=tk.W, pady=2)
        self.edge_var = tk.StringVar(value='canny')
        edge_combo = ttk.Combobox(left_panel, textvariable=self.edge_var,
                                 values=['canny', 'sobel', 'laplacian', 'prewitt', 'scharr'])
        edge_combo.pack(fill=tk.X, pady=2)
        
        # é¢åæ»¤æ³¢å¨éé¡¹
        ttk.Label(left_panel, text="é¢åæ»¤æ³¢å").pack(anchor=tk.W, pady=2)
        self.filter_var = tk.StringVar(value='butterworth_lowpass')
        filter_combo = ttk.Combobox(left_panel, textvariable=self.filter_var,
                                   values=['ideal_lowpass', 'ideal_highpass',
                                          'butterworth_lowpass', 'butterworth_highpass',
                                          'gaussian_lowpass', 'gaussian_highpass'])
        filter_combo.pack(fill=tk.X, pady=2)
        
        ttk.Label(left_panel, text="æªæ­¢é¢ç:").pack(anchor=tk.W, pady=2)
        self.cutoff_var = tk.IntVar(value=30)
        ttk.Spinbox(left_panel, from_=5, to=100, textvariable=self.cutoff_var).pack(fill=tk.X, pady=2)
        
        # å¤çæé®
        ttk.Separator(left_panel, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)
        ttk.Button(left_panel, text="æ§è¡å¤ç", command=self._run_all_processing).pack(fill=tk.X, pady=5)
        
        # ç¶ææ 
        self.status_var = tk.StringVar(value="å°±ç»ª")
        status_bar = ttk.Label(left_panel, textvariable=self.status_var, 
                              relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(fill=tk.X, side=tk.BOTTOM, pady=5)
        
        # å³ä¾§ - å¾åæ¾ç¤ºåºå
        right_panel = ttk.LabelFrame(main_frame, text="å¾åæ¾ç¤º", padding="10")
        right_panel.grid(row=1, column=1, sticky=(tk.N, tk.S, tk.E, tk.W), padx=5, pady=5)
        right_panel.columnconfigure(0, weight=1)
        right_panel.rowconfigure(0, weight=1)
        
        # å¾åæ ç­¾
        self.image_label = ttk.Label(right_panel, text="è¯·ç¹å»\"æå¼å¾å\"å è½½å¾ç")
        self.image_label.grid(row=0, column=0, sticky=(tk.N, tk.S, tk.E, tk.W))
        
        # ç»æææ¬æ¡        self.result_text = tk.Text(right_panel, height=8, wrap=tk.WORD)
        self.result_text.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=5)
        
        # æ»å¨æ        scrollbar = ttk.Scrollbar(right_panel, orient=tk.VERTICAL, command=self.result_text.yview)
        scrollbar.grid(row=1, column=1, sticky=(tk.N, tk.S))
        self.result_text['yscrollcommand'] = scrollbar.set
    
    def _open_image(self):
        """æå¼å¾åæä»¶"""
        file_path = filedialog.askopenfilename(
            title="éæ©å¾åæä»¶",
            filetypes=[
                ("å¾åæä»¶", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                ("æææä», "*.*")
            ]
        )
        
        if file_path:
            self.current_image = cv2.imread(file_path)
            if self.current_image is not None:
                self._display_image(self.current_image)
                self.logger.info(f"å è½½å¾å: {file_path}")
                self.status_var.set(f"å·²å è½ {Path(file_path).name}")
                self._update_result_text(f"å¾åä¿¡æ¯:\n")
                self._update_result_text(f"  å°ºå¯¸: {self.current_image.shape[1]} x {self.current_image.shape[0]}\n")
                self._update_result_text(f"  éé: {self.current_image.shape[2] if len(self.current_image.shape) == 3 else 1}\n")
            else:
                messagebox.showerror("éè¯¯", "æ æ³è¯»åå¾åæä»¶")
    
    def _open_video(self):
        """æå¼è§é¢æä»¶"""
        file_path = filedialog.askopenfilename(
            title="éæ©è§é¢æä»¶",
            filetypes=[
                ("è§é¢æä»¶", "*.mp4 *.avi *.mkv *.mov"),
                ("æææä», "*.*")
            ]
        )
        
        if file_path:
            self.logger.info(f"å è½½è§é¢: {file_path}")
            messagebox.showinfo("è§é¢å¤ç", "è§é¢å¤çåè½éè¦å¨å½ä»¤è¡æ¨¡å¼ä¸ä½¿ç¨\n" +
                              f"è¯·è¿è¡ python main.py -v \"{file_path}\"")
    
    def _save_result(self):
        """ä¿å­å¤çç»æ"""
        if self.processed_image is None:
            messagebox.showwarning("è­¦å", "æ²¡æå¯ä¿å­çå¤çç»æ")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="ä¿å­ç»æ",
            defaultextension=".png",
            filetypes=[
                ("PNGå¾å", "*.png"),
                ("JPEGå¾å", "*.jpg"),
                ("æææä», "*.*")
            ]
        )
        
        if file_path:
            cv2.imwrite(file_path, self.processed_image)
            self.logger.info(f"ä¿å­ç»æ: {file_path}")
            self.status_var.set(f"å·²ä¿å­ {Path(file_path).name}")
    
    def _display_image(self, image, max_size=(800, 600)):
        """å¨çé¢ä¸æ¾ç¤ºå¾å"""
        # è°æ´å¾åå¤§å°ä»¥éåºæ¾ç¤ºåºå
        h, w = image.shape[:2]
        scale = min(max_size[0] / w, max_size[1] / h)
        
        if scale < 1:
            new_w = int(w * scale)
            new_h = int(h * scale)
            image = cv2.resize(image, (new_w, new_h))
        
        # è½¬æ¢é¢è²æ ¼å¼ (BGR -> RGB)
        if len(image.shape) == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        # è½¬æ¢ä¸ºPILå¾å
        pil_image = Image.fromarray(image_rgb)
        
        # è½¬æ¢ä¸ºTkinterå¾å
        tk_image = ImageTk.PhotoImage(pil_image)
        
        # æ´æ°æ¾ç¤º
        self.image_label.config(image=tk_image)
        self.image_label.image = tk_image  # ä¿æå¼ç¨
    
    def _update_result_text(self, text):
        """æ´æ°ç»æææ¬æ¡""
        self.result_text.insert(tk.END, text)
        self.result_text.see(tk.END)
    
    def _clear_result_text(self):
        """æ¸ç©ºç»æææ¬æ¡""
        self.result_text.delete(1.0, tk.END)
    
    def _run_in_thread(self, target_func):
        """å¨åå°çº¿ç¨ä¸­è¿è¡å½æ°"""
        thread = threading.Thread(target=target_func)
        thread.daemon = True
        thread.start()
    
    def _run_preprocessing(self):
        """è¿è¡é¢å¤ç""
        if self.current_image is None:
            messagebox.showwarning("è­¦å", "è¯·åå è½½å¾å")
            return
        
        def process():
            self.status_var.set("æ­£å¨é¢å¤ç..")
            method = self.preprocess_var.get()
            auto_params = self.auto_params_var.get()
            
            preprocessed = self.preprocessor.preprocess(
                self.current_image, 
                method=method,
                auto_params=auto_params
            )
            
            self.processed_image = preprocessed
            self._display_image(preprocessed)
            
            self.status_var.set("é¢å¤çå®æ)
            self.logger.info(f"é¢å¤çå®æ æ¹æ³={method}, èªå¨åæ°={auto_params}")
        
        self._run_in_thread(process)
    
    def _run_edge_detection(self):
        """è¿è¡è¾¹ç¼æ£æµ""
        if self.current_image is None:
            messagebox.showwarning("è­¦å", "è¯·åå è½½å¾å")
            return
        
        def process():
            self.status_var.set("æ­£å¨è¾¹ç¼æ£æµ..")
            method = self.edge_var.get()
            
            gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
            detector = EdgeDetector()
            edges = detector.detect(gray, method=method)
            
            self.processed_image = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            self._display_image(self.processed_image)
            
            self.status_var.set("è¾¹ç¼æ£æµå®æ)
            self._update_result_text(f"è¾¹ç¼æ£æµ æ¹æ³={method}\n")
        
        self._run_in_thread(process)
    
    def _run_parking_detection(self):
        """è¿è¡åè½¦ä½æ£æµ""
        if self.current_image is None:
            messagebox.showwarning("è­¦å", "è¯·åå è½½å¾å")
            return
        
        def process():
            self.status_var.set("æ­£å¨æ£æµåè½¦ä½...")
            
            # é¢å¤ç            preprocessed = self.preprocessor.preprocess(
                self.current_image,
                method=self.preprocess_var.get()
            )
            
            # æ£æµ            result = self.parking_detector.detect(
                self.current_image, 
                preprocessed
            )
            
            self.processed_image = result['visualization']
            self._display_image(self.processed_image)
            
            # æ´æ°ç»æ
            self._clear_result_text()
            self._update_result_text("åè½¦ä½æ£æµç»æ\n")
            self._update_result_text(f"  æ»è®¡: {len(result['spaces'])}\n")
            self._update_result_text(f"  å ç¨: {result['occupied_count']}\n")
            self._update_result_text(f"  ç©ºé²: {result['empty_count']}\n")
            
            self.status_var.set("åè½¦ä½æ£æµå®æ)
        
        self._run_in_thread(process)
    
    def _run_plate_recognition(self):
        """è¿è¡è½¦çè¯å«"""
        if self.current_image is None:
            messagebox.showwarning("è­¦å", "è¯·åå è½½å¾å")
            return
        
        def process():
            self.status_var.set("æ­£å¨è¯å«è½¦ç...")
            
            # é¢å¤ç            preprocessed = self.preprocessor.preprocess(
                self.current_image,
                method=self.preprocess_var.get()
            )
            
            # è¯å«
            result = self.plate_recognizer.recognize(
                self.current_image,
                preprocessed
            )
            
            self.processed_image = result['visualization']
            self._display_image(self.processed_image)
            
            # æ´æ°ç»æ
            self._clear_result_text()
            self._update_result_text("è½¦çè¯å«ç»æ:\n")
            self._update_result_text(f"  æ£æµå° {len(result['plates'])} ä¸ªè½¦ç\n")
            
            if result['plate_text']:
                self._update_result_text(f"  æä½³ç»æ {result['plate_text']}\n")
                self._update_result_text(f"  ç½®ä¿¡åº {result['confidence']:.2f}\n")
            
            self.status_var.set("è½¦çè¯å«å®æ")
        
        self._run_in_thread(process)
    
    def _run_frequency_processing(self):
        """è¿è¡é¢åå¤ç"""
        if self.current_image is None:
            messagebox.showwarning("è­¦å", "è¯·åå è½½å¾å")
            return
        
        def process():
            self.status_var.set("æ­£å¨é¢åå¤ç...")
            
            # é¢å¤ç            if len(self.current_image.shape) == 3:
                gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = self.current_image
            
            # é¢åå¤ç
            result = self.freq_processor.process(
                gray,
                filter_type=self.filter_var.get(),
                cutoff=self.cutoff_var.get()
            )
            
            self.processed_image = result['visualization']
            self._display_image(self.processed_image)
            
            self._clear_result_text()
            self._update_result_text(f"é¢åå¤ç: {self.filter_var.get()}\n")
            self._update_result_text(f"æªæ­¢é¢ç: {self.cutoff_var.get()}\n")
            
            self.status_var.set("é¢åå¤çå®æ")
        
        self._run_in_thread(process)
    
    def _run_all_processing(self):
        """è¿è¡å¨é¨å¤çæµç¨"""
        if self.current_image is None:
            messagebox.showwarning("è­¦å", "è¯·åå è½½å¾å")
            return
        
        def process():
            self.status_var.set("æ­£å¨æ§è¡å¨é¨å¤çæµç¨...")
            self._clear_result_text()
            self._update_result_text("å¼å§å¨é¨å¤çæµç¨..\n\n")
            
            # 1. é¢å¤ç            self._update_result_text("[1/4] é¢å¤ç..\n")
            preprocessed = self.preprocessor.preprocess(
                self.current_image,
                method=self.preprocess_var.get(),
                auto_params=self.auto_params_var.get()
            )
            
            # 2. åè½¦ä½æ£æµ            self._update_result_text("[2/4] åè½¦ä½æ£æµ..\n")
            parking_result = self.parking_detector.detect(
                self.current_image,
                preprocessed
            )
            
            # 3. è½¦çè¯å«
            self._update_result_text("[3/4] è½¦çè¯å«...\n")
            plate_result = self.plate_recognizer.recognize(
                self.current_image,
                preprocessed
            )
            
            # 4. é¢åå¤ç
            self._update_result_text("[4/4] é¢åå¤ç...\n")
            if len(preprocessed.shape) == 3:
                gray = cv2.cvtColor(preprocessed, cv2.COLOR_BGR2GRAY)
            else:
                gray = preprocessed
            
            freq_result = self.freq_processor.process(
                gray,
                filter_type=self.filter_var.get(),
                cutoff=self.cutoff_var.get()
            )
            
            # ç»åç»æ
            self.processed_image = parking_result['visualization']
            self._display_image(self.processed_image)
            
            # è¾åºè¯¦ç»ç»æ
            self._update_result_text("\n=== å¤çç»æ ===\n\n")
            
            self._update_result_text("åè½¦ä½æ£æµ\n")
            self._update_result_text(f"  æ»è®¡: {len(parking_result['spaces'])}\n")
            self._update_result_text(f"  å ç¨: {parking_result['occupied_count']}\n")
            self._update_result_text(f"  ç©ºé²: {parking_result['empty_count']}\n\n")
            
            self._update_result_text("è½¦çè¯å«:\n")
            self._update_result_text(f"  æ£æµå°: {len(plate_result['plates'])} ä¸ªè½¦ç\n")
            if plate_result['plate_text']:
                self._update_result_text(f"  è¯å«ç»æ: {plate_result['plate_text']}\n")
                self._update_result_text(f"  ç½®ä¿¡åº {plate_result['confidence']:.2f}\n\n")
            
            self.status_var.set("å¨é¨å¤çå®æ")
            self.logger.info("å¨é¨å¤çæµç¨å®æ")
        
        self._run_in_thread(process)
    
    def _run_day_night_comparison(self):
        """è¿è¡ç½å¤©/å¤é´å¯¹æ¯åæ"""
        messagebox.showinfo("åè½è¯´æ", "è¯·å¨å½ä»¤è¡æ¨¡å¼ä¸ä½¿ç¨æ­¤åè\n" +
                          "python main.py -d")
    
    def _run_filter_comparison(self):
        """è¿è¡æ»¤æ³¢å¨æ¯è¾""
        if self.current_image is None:
            messagebox.showwarning("è­¦å", "è¯·åå è½½å¾å")
            return
        
        def process():
            self.status_var.set("æ­£å¨æ¯è¾æ»¤æ³¢å¨ææ..")
            
            if len(self.current_image.shape) == 3:
                gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = self.current_image
            
            # æ¯è¾æ»¤æ³¢å            self.freq_processor.compare_filters(gray, cutoff=30)
            
            self.status_var.set("æ»¤æ³¢å¨æ¯è¾å®æ)
        
        self._run_in_thread(process)
    
    def _run_edge_comparison(self):
        """è¿è¡è¾¹ç¼æ£æµæ¯è¾""
        if self.current_image is None:
            messagebox.showwarning("è­¦å", "è¯·åå è½½å¾å")
            return
        
        def process():
            self.status_var.set("æ­£å¨æ¯è¾è¾¹ç¼æ£æµæ¹æ³..")
            
            gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
            detector = EdgeDetector()
            
            results = detector.compare_methods(gray)
            
            # åå»ºå¯¹æ¯å            images = [results[name] for name in results.keys()]
            titles = list(results.keys())
            
            comparison = ImageUtils.create_grid_image(
                images, 
                grid_shape=(2, 3),
                titles=titles
            )
            
            self.processed_image = comparison
            self._display_image(comparison)
            
            self.status_var.set("è¾¹ç¼æ£æµæ¯è¾å®æ)
        
        self._run_in_thread(process)
    
    def _show_help(self):
        """æ¾ç¤ºå¸®å©ä¿¡æ¯"""
        help_text = """
åè½¦åºå¾åå¤çç³»ç»- ä½¿ç¨è¯´æ

åºæ¬æä½:
1. ç¹å»"æå¼å¾å"å è½½å¾ç
2. éæ©å·¦ä¾§çå¤çéé¡¹
3. ç¹å»å·¥å·æ çç¸åºæé®æ§è¡å¤ç
4. å¤çç»æä¼æ¾ç¤ºå¨å³ä¾§

å¤çæ¨¡å¼:
- é¢å¤ç ç°åº¦åãæ»¤æ³¢ãå¢å¼- è¾¹ç¼æ£æµ CannyãSobelãLaplacianç­- åè½¦ä½æ£æµ èªå¨æ£æµåè½¦ä½å ç¨ç¶æ- è½¦çè¯å«: æåå¹¶è¯å«è½¦çå·ç - é¢åå¤ç: é¢åæ»¤æ³¢ä¸å¢å¼
å¿«æ·é
- Ctrl+O: æå¼å¾å
- Ctrl+S: ä¿å­ç»æ
- Ctrl+Q: éå
é«çº§åè½:
- èªå¨åæ°è°è: æ ¹æ®å¾åç¹å¾èªå¨è°æ´å¤çåæ°
- å¤å¸§èå: è§é¢æ¨¡å¼ä¸æé«æ£æµç¨³å®æ- ç½å¤©/å¤é´å¯¹æ¯: åæä¸ååç§æ¡ä»¶ä¸çææ

å¦æé®é¢ï¼è¯·æ¥çé¡¹ç®ææ¡£ã        """
        messagebox.showinfo("ä½¿ç¨è¯´æ", help_text)
    
    def _show_about(self):
        """æ¾ç¤ºå³äºå¯¹è¯æ¡""
        about_text = """
åè½¦åºå¾åå¤çç³»ç»v1.0
æ°å­å¾åå¤çè¯¾ç¨é¡¹ç®

åè½:
âåè½¦ä½åºååæä¸å ç¨å¤æ­
âåéè½¦çåºåæåä¸è¯å«
âé¢åå¢å¼ºä¸æ»¤æ³¢å¨è®¾è®¡
âå¤å¸§èåä¸å¤æåºæ¯å¤ç
ææ¯æ :
âOpenCV - å¾åå¤ç
âNumPy - æ°å¼è®¡ç®âSciPy - é¢ååæ
âTkinter - å¾å½¢çé¢

Â© 2024 æ°å­å¾åå¤çè¯¾ç¨ç»        """
        messagebox.showinfo("å³äº", about_text)
    
    def run(self):
        """è¿è¡GUI"""
        self.root.mainloop()


# å¦æç´æ¥è¿è¡æ­¤æä»if __name__ == '__main__':
    app = ParkingLotGUI()
    app.run()
