# -*- coding: utf-8 -*-
"""
å¾åé¢å¤çæ¨¡ååå«ç°åº¦åãæ»¤æ³¢ãå¢å¼ºãå»åªç­åè½
"""

import cv2
import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter


class ImagePreprocessor:
    """å¾åé¢å¤çç±»"""
    
    def __init__(self):
        """åå§åé¢å¤çå""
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
        ç»¼åé¢å¤çæµç¨        
        Args:
            image: è¾å¥å¾å (BGRæ ¼å¼)
            method: é¢å¤çæ¹æ³('standard', 'night', 'shadow', 'rainy')
            auto_params: æ¯å¦èªå¨è°èåæ°
            **kwargs: é¢å¤åæ°
        
        Returns:
            preprocessed: é¢å¤çåçå¾å        """
        if auto_params:
            params = self.auto_adjust_params(image)
        else:
            params = self.default_params.copy()
            params.update(kwargs)
        
        result = image.copy()
        
        # æ ¹æ®ä¸ååºæ¯éæ©é¢å¤çæ¹æ³        if method == 'night':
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
        """ç°åº¦å""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image
    
    def reduce_noise(self, image, method='gaussian', **kwargs):
        """
        éåªå¤ç
        
        Args:
            image: è¾å¥å¾å
            method: éåªæ¹æ³ ('gaussian', 'median', 'bilateral', 'nlmeans')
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
            # éå±é¨åå¼å»åªï¼æææ´å¥½ä½è¾æ¢ï¼
            if len(image.shape) == 3:
                return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
            else:
                return cv2.fastNlMeansDenoising(image, None, 10, 7, 21)
        
        return image
    
    def enhance_contrast(self, image, method='clahe', **kwargs):
        """
        å¯¹æ¯åº¦å¢å¼        
        Args:
            image: è¾å¥å¾å
            method: å¢å¼ºæ¹æ³ ('clahe', 'histeq', 'gamma')
        """
        params = self.default_params.copy()
        params.update(kwargs)
        
        is_color = len(image.shape) == 3
        
        if method == 'clahe':
            # CLAHE (å¯¹æ¯åº¦åéçèªéåºç´æ¹å¾åè¡¡å)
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
            # ç´æ¹å¾åè¡¡å
            if is_color:
                ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
                ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
                return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
            else:
                return cv2.equalizeHist(image)
        
        elif method == 'gamma':
            # Gammaæ ¡æ­£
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
        ä½åç§å¢å¼ºï¼éç¨äºå¤é´å¾åï¼
        
        Args:
            image: è¾å¥å¾å
            method: å¢å¼ºæ¹æ³ ('msrcr', 'gamma', 'retinex')
        """
        if method == 'gamma':
            # Gammaæ ¡æ­£å¢å¼ºæé¨
            return self.enhance_contrast(image, method='gamma', gamma=0.6)
        
        elif method == 'msrcr':
            # å¤å°ºåº¦Retinex with Color Restoration (MSRCR)
            return self._msrcr(image, **kwargs)
        
        elif method == 'retinex':
            # ç®åRetinex
            return self._retinex(image)
        
        return image
    
    def _retinex(self, image, sigma=30):
        """Retinexç®æ³"""
        result = np.float32(image)
        
        for i in range(3):
            channel = result[:, :, i]
            log_channel = np.log(channel + 1)
            log_blur = np.log(cv2.GaussianBlur(channel, (0, 0), sigma) + 1)
            result[:, :, i] = (log_channel - log_blur) * 128 + 128
        
        result = np.clip(result, 0, 255).astype(np.uint8)
        return result
    
    def _msrcr(self, image, sigma_list=[15, 80, 250], alpha=125, beta=46):
        """MSRCRç®æ³"""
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
        é´å½±å»é¤
        
        Args:
            image: è¾å¥å¾å
        """
        # ä½¿ç¨å½¢æå­¦é­è¿ç®ä¼°è®¡èæ        gray = self.grayscale(image)
        
        # å¤§æ ¸é­è¿ç®è·åèæ        kernel_size = kwargs.get('shadow_kernel', 25)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
        
        # èæ¯åé¤
        diff = 255 - cv2.subtract(background, gray)
        
        # æ¢å¤åå¾è²å½©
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
        é¨æ»´å»é¤
        
        Args:
            image: è¾å¥å¾å
        """
        # ä½¿ç¨å¼å¯¼æ»¤æ³¢å»é¤é¨æ»´
        gray = self.grayscale(image)
        
        # æ£æµé«é¢åªå£°ï¼é¨æ»´ï¼        kernel = np.ones((3, 3), np.float32) / 9
        smoothed = cv2.filter2D(gray, -1, kernel)
        
        # é«é¢æå
        high_freq = cv2.subtract(gray, smoothed)
        
        # éå¼å¤çå»é¤é¨æ»        _, mask = cv2.threshold(high_freq, 30, 255, cv2.THRESH_BINARY)
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
        
        # ä¿®å¤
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
        å½¢æå­¦æä½
        
        Args:
            image: è¾å¥å¾å
            operation: æä½ç±»å ('erode', 'dilate', 'open', 'close', 'gradient')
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
        èªå¨è°èé¢å¤çåæ        
        Args:
            image: è¾å¥å¾å
        
        Returns:
            params: èªå¨è°èåçåæ°
        """
        params = self.default_params.copy()
        gray = self.grayscale(image)
        
        # åæå¾åç»è®¡ç¹å¾
        mean_brightness = np.mean(gray)
        std_brightness = np.std(gray)
        noise_level = self._estimate_noise(gray)
        
        print(f"  å¾ååæ - å¹³åäº®åº¦: {mean_brightness:.1f}, æ åå· {std_brightness:.1f}, åªå£°æ°´å¹³: {noise_level:.2f}")
        
        # æ ¹æ®å¾åç¹å¾è°æ´åæ°
        # äº®åº¦è°è
        if mean_brightness < 80:  # æå¾å            params['clahe_clip'] = 3.0
            params['gamma'] = 0.7
        elif mean_brightness > 200:  # äº®å¾å            params['clahe_clip'] = 1.5
            params['gamma'] = 1.3
        
        # å¯¹æ¯åº¦è°è        if std_brightness < 40:  # ä½å¯¹æ¯åº¦
            params['clahe_grid'] = (4, 4)
        
        # åªå£°è°è
        if noise_level > 10:  # é«åªå£            params['gaussian_sigma'] = 1.5
            params['median_kernel'] = 7
        
        print(f"  èªå¨è°èåæ°å®æ")
        return params
    
    def _estimate_noise(self, gray_image):
        """ä¼°è®¡å¾ååªå£°æ°´å¹³"""
        # ä½¿ç¨Laplacianç®å­ä¼°è®¡åªå£°
        laplacian = cv2.Laplacian(gray_image, cv2.CV_64F)
        return np.std(laplacian)


class EdgeDetector:
    """è¾¹ç¼æ£æµç±»"""
    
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
        è¾¹ç¼æ£æµ        
        Args:
            image: è¾å¥å¾å
            method: æ£æµæ¹æ³        """
        if method in self.methods:
            return self.methods[method](image, **kwargs)
        return self.canny(image, **kwargs)
    
    def canny(self, image, low_threshold=50, high_threshold=150, auto_threshold=False):
        """Cannyè¾¹ç¼æ£æµ""
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        if auto_threshold:
            # èªå¨éå¼è®¡ç®ï¼åºäºå¾åä¸­å¼ï¼
            median = np.median(gray)
            low_threshold = max(0, 0.33 * median)
            high_threshold = min(255, 1.33 * median)
        
        return cv2.Canny(gray, low_threshold, high_threshold)
    
    def sobel(self, image, ksize=3):
        """Sobelè¾¹ç¼æ£æµ""
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
        
        magnitude = np.sqrt(sobelx**2 + sobely**2)
        return np.uint8(np.clip(magnitude, 0, 255))
    
    def laplacian(self, image):
        """Laplacianè¾¹ç¼æ£æµ""
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return np.uint8(np.absolute(laplacian))
    
    def prewitt(self, image):
        """Prewittè¾¹ç¼æ£æµ""
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        kernelx = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]])
        kernely = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]])
        
        prewittx = cv2.filter2D(gray, -1, kernelx)
        prewitty = cv2.filter2D(gray, -1, kernely)
        
        return cv2.addWeighted(prewittx, 0.5, prewitty, 0.5, 0)
    
    def roberts(self, image):
        """Robertsè¾¹ç¼æ£æµ""
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        kernelx = np.array([[1, 0], [0, -1]])
        kernely = np.array([[0, 1], [-1, 0]])
        
        robertsx = cv2.filter2D(gray, -1, kernelx)
        robertsy = cv2.filter2D(gray, -1, kernely)
        
        return cv2.addWeighted(robertsx, 0.5, robertsy, 0.5, 0)
    
    def scharr(self, image):
        """Scharrè¾¹ç¼æ£æµ""
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        scharrx = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
        scharry = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
        
        magnitude = np.sqrt(scharrx**2 + scharry**2)
        return np.uint8(np.clip(magnitude, 0, 255))
    
    def compare_methods(self, image):
        """
        æ¯è¾ä¸åè¾¹ç¼æ£æµæ¹æ³çææ
        
        Args:
            image: è¾å¥å¾å
        
        Returns:
            comparison: å¯¹æ¯ç»æå­å¸
        """
        results = {}
        for name, func in self.methods.items():
            results[name] = func(image)
        return results
