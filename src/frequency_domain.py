# -*- coding: utf-8 -*-
"""
é¢åå¤çæ¨¡å
å®ç°é¢åå¢å¼ºãæ»¤æ³¢å¨è®¾è®¡ä¸æææ¯è¾"""

import cv2
import numpy as np
from scipy import fftpack
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt


class FrequencyDomainProcessor:
    """é¢åå¤çå""
    
    def __init__(self):
        """åå§åå¤çå¨"""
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
        é¢åå¤çä¸»å½æ        
        Args:
            image: è¾å¥å¾å
            operations: æä½åè¡¨
            **kwargs: é¢å¤åæ°
        
        Returns:
            result: å¤çç»æå­å¸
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
        
        # è½¬æ¢ä¸ºç°åº¦å¾
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # 1. è®¡ç®DFT
        if 'dft' in operations:
            print("  è®¡ç®ç¦»æ£åéå¶åæDFT)...")
            dft, spectrum = self._compute_dft(gray)
            result['dft'] = dft
            result['spectrum'] = spectrum
        
        # 2. é¢åæ»¤æ³¢
        if 'filter' in operations:
            print("  åºç¨é¢åæ»¤æ³¢å..")
            filter_type = kwargs.get('filter_type', 'butterworth_lowpass')
            cutoff = kwargs.get('cutoff', 30)
            order = kwargs.get('order', 2)
            
            filtered_dft, mask = self.apply_filter(
                dft, filter_type, cutoff, order
            )
            
            result['filtered_dft'] = filtered_dft
            result['filter_mask'] = mask
            result['filtered_spectrum'] = self._compute_spectrum(filtered_dft)
        
        # 3. éDFT
        if 'idft' in operations:
            print("  è®¡ç®éç¦»æ£åéå¶åæ¢(IDFT)...")
            filtered_image = self._compute_idft(filtered_dft)
            result['filtered_image'] = np.uint8(np.clip(filtered_image, 0, 255))
        
        # 4. çæå¯è§å        result['visualization'] = self._visualize_frequency_results(result)
        
        return result
    
    def _compute_dft(self, image):
        """
        è®¡ç®äºç»´ç¦»æ£åéå¶åæ        
        Args:
            image: è¾å¥ç°åº¦å¾å
        
        Returns:
            dft: DFTç»æ
            spectrum: å¹åº¦è°        """
        # è½¬æ¢ä¸ºæµ®ç¹æ°
        f = np.float32(image)
        
        # è®¡ç®DFT
        dft = cv2.dft(f, flags=cv2.DFT_COMPLEX_OUTPUT)
        
        # é¢è°±ä¸­å¿å        dft_shifted = np.fft.fftshift(dft)
        
        # è®¡ç®å¹åº¦è°        spectrum = self._compute_spectrum(dft_shifted)
        
        return dft_shifted, spectrum
    
    def _compute_spectrum(self, dft):
        """è®¡ç®å¹åº¦è°""
        real = dft[:, :, 0]
        imag = dft[:, :, 1]
        magnitude = np.sqrt(real**2 + imag**2)
        
        # å¯¹æ°åæ¢å¢å¼ºå¯è§å        magnitude_log = np.log1p(magnitude)
        
        # å½ä¸åå°0-255
        magnitude_norm = np.uint8(255 * magnitude_log / np.max(magnitude_log))
        
        return magnitude_norm
    
    def _compute_idft(self, dft_shifted):
        """
        è®¡ç®éç¦»æ£åéå¶åæ¢
        
        Args:
            dft_shifted: ä¸­å¿ååçDFTç»æ
        
        Returns:
            image: éå»ºçå¾å        """
        # é¢è°±å»ä¸­å¿å
        dft_ishifted = np.fft.ifftshift(dft_shifted)
        
        # è®¡ç®IDFT
        img_back = cv2.idft(dft_ishifted)
        
        # æåå®é¨
        img_back = cv2.magnitude(img_back[:, :, 0], img_back[:, :, 1])
        
        # å½ä¸å        cv2.normalize(img_back, img_back, 0, 255, cv2.NORM_MINMAX)
        
        return img_back
    
    def apply_filter(self, dft, filter_type, cutoff, order=2):
        """
        åºç¨é¢åæ»¤æ³¢å        
        Args:
            dft: DFTç»æ
            filter_type: æ»¤æ³¢å¨ç±»å            cutoff: æªæ­¢é¢ç
            order: æ»¤æ³¢å¨é¶æ°ï¼ç¨äºButterworthï¼        
        Returns:
            filtered_dft: æ»¤æ³¢åçDFT
            mask: æ»¤æ³¢å¨æ©ç         """
        rows, cols = dft.shape[:2]
        crow, ccol = rows // 2, cols // 2
        
        # çææ»¤æ³¢å¨æ©ç         if filter_type in self.filter_types:
            mask = self.filter_types[filter_type](rows, cols, crow, ccol, cutoff, order)
        else:
            mask = np.ones((rows, cols), np.float32)
        
        # æ©å±ä¸ºåééï¼å®é¨åèé¨ï¼        mask = np.stack([mask, mask], axis=2)
        
        # åºç¨æ»¤æ³¢å        filtered_dft = dft * mask
        
        return filtered_dft, mask[:, :, 0]
    
    def _ideal_lowpass(self, rows, cols, crow, ccol, cutoff, order=None):
        """çæ³ä½éæ»¤æ³¢å¨"""
        mask = np.zeros((rows, cols), np.float32)
        for i in range(rows):
            for j in range(cols):
                d = np.sqrt((i - crow)**2 + (j - ccol)**2)
                if d <= cutoff:
                    mask[i, j] = 1
        return mask
    
    def _ideal_highpass(self, rows, cols, crow, ccol, cutoff, order=None):
        """çæ³é«éæ»¤æ³¢å¨"""
        return 1 - self._ideal_lowpass(rows, cols, crow, ccol, cutoff)
    
    def _butterworth_lowpass(self, rows, cols, crow, ccol, cutoff, order=2):
        """Butterworthä½éæ»¤æ³¢å¨"""
        mask = np.zeros((rows, cols), np.float32)
        for i in range(rows):
            for j in range(cols):
                d = np.sqrt((i - crow)**2 + (j - ccol)**2)
                if d > 0:
                    mask[i, j] = 1 / (1 + (d / cutoff)**(2 * order))
                else:
                    mask[i, j] = 1
        return mask
    
    def _butterworth_highpass(self, rows, cols, crow, ccol, cutoff, order=2):
        """Butterworthé«éæ»¤æ³¢å¨"""
        mask = np.zeros((rows, cols), np.float32)
        for i in range(rows):
            for j in range(cols):
                d = np.sqrt((i - crow)**2 + (j - ccol)**2)
                if d > 0:
                    mask[i, j] = 1 / (1 + (cutoff / d)**(2 * order))
                else:
                    mask[i, j] = 0
        return mask
    
    def _gaussian_lowpass(self, rows, cols, crow, ccol, cutoff, order=None):
        """é«æ¯ä½éæ»¤æ³¢å¨"""
        mask = np.zeros((rows, cols), np.float32)
        for i in range(rows):
            for j in range(cols):
                d = np.sqrt((i - crow)**2 + (j - ccol)**2)
                mask[i, j] = np.exp(-(d**2) / (2 * cutoff**2))
        return mask
    
    def _gaussian_highpass(self, rows, cols, crow, ccol, cutoff, order=None):
        """é«æ¯é«éæ»¤æ³¢å¨"""
        return 1 - self._gaussian_lowpass(rows, cols, crow, ccol, cutoff)
    
    def _homomorphic_filter(self, rows, cols, crow, ccol, cutoff, order=2):
        """åææ»¤æ³¢å¨"""
        gamma_l = 0.5  # ä½é¢å¢ç
        gamma_h = 2.0  # é«é¢å¢ç
        c = 1.0
        
        mask = np.zeros((rows, cols), np.float32)
        for i in range(rows):
            for j in range(cols):
                d = np.sqrt((i - crow)**2 + (j - ccol)**2)
                h = 1 - np.exp(-c * (d**2) / (cutoff**2))
                mask[i, j] = (gamma_h - gamma_l) * h + gamma_l
        return mask
    
    def compare_filters(self, image, cutoff=30):
        """
        æ¯è¾ä¸åæ»¤æ³¢å¨çææ
        
        Args:
            image: è¾å¥å¾å
            cutoff: æªæ­¢é¢ç
        
        Returns:
            comparison: å¯¹æ¯ç»æ
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # è®¡ç®DFT
        dft, spectrum = self._compute_dft(gray)
        
        results = {
            'original': gray,
            'spectrum': spectrum,
            'filters': {}
        }
        
        # æµè¯åç§æ»¤æ³¢å        filter_configs = [
            ('ideal_lowpass', 'çæ³ä½é),
            ('ideal_highpass', 'çæ³é«é),
            ('butterworth_lowpass', 'Butterworthä½é),
            ('butterworth_highpass', 'Butterworthé«é),
            ('gaussian_lowpass', 'é«æ¯ä½é),
            ('gaussian_highpass', 'é«æ¯é«é),
        ]
        
        for filter_type, name in filter_configs:
            filtered_dft, mask = self.apply_filter(dft, filter_type, cutoff)
            filtered_image = self._compute_idft(filtered_dft)
            filtered_spectrum = self._compute_spectrum(filtered_dft)
            
            results['filters'][name] = {
                'image': np.uint8(np.clip(filtered_image, 0, 255)),
                'spectrum': filtered_spectrum,
                'mask': mask
            }
        
        # çæå¯¹æ¯å        self._visualize_filter_comparison(results, cutoff)
        
        return results
    
    def _visualize_filter_comparison(self, results, cutoff):
        """å¯è§åæ»¤æ³¢å¨å¯¹æ¯ç»æ"""
        n_filters = len(results['filters'])
        fig, axes = plt.subplots(n_filters, 3, figsize=(15, 4 * n_filters))
        
        if n_filters == 1:
            axes = axes.reshape(1, -1)
        
        for i, (name, data) in enumerate(results['filters'].items()):
            # æ»¤æ³¢å¨æ©ç             axes[i, 0].imshow(data['mask'], cmap='gray')
            axes[i, 0].set_title(f'{name} - æ»¤æ³¢å¨æ©ç )
            axes[i, 0].axis('off')
            
            # æ»¤æ³¢åé¢è°            axes[i, 1].imshow(data['spectrum'], cmap='gray')
            axes[i, 1].set_title(f'{name} - æ»¤æ³¢åé¢è°)
            axes[i, 1].axis('off')
            
            # æ»¤æ³¢ç»æ
            axes[i, 2].imshow(data['image'], cmap='gray')
            axes[i, 2].set_title(f'{name} - æ»¤æ³¢ç»æ')
            axes[i, 2].axis('off')
        
        plt.tight_layout()
        plt.suptitle(f'é¢åæ»¤æ³¢å¨æææ¯è¾(æªæ­¢é¢ç={cutoff})', y=1.02)
        plt.show()
    
    def enhance_sharpness(self, image, method='unsharp', **kwargs):
        """
        éåå¢å¼º
        
        Args:
            image: è¾å¥å¾å
            method: éåæ¹æ³ ('unsharp', 'laplacian_freq', 'highboost')
        """
        if method == 'unsharp':
            # ééåæ©è            return self._unsharp_mask(image, **kwargs)
        
        elif method == 'laplacian_freq':
            # é¢åLaplacianå¢å¼º
            return self._laplacian_frequency(image, **kwargs)
        
        elif method == 'highboost':
            # é«æåæ»¤æ³            return self._highboost_filter(image, **kwargs)
        
        return image
    
    def _unsharp_mask(self, image, amount=1.5, radius=10):
        """ééåæ©è""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # è®¡ç®DFT
        dft, _ = self._compute_dft(gray)
        
        # åºç¨é«éæ»¤æ³¢å¨
        rows, cols = dft.shape[:2]
        crow, ccol = rows // 2, cols // 2
        
        # åå»ºé«éæ©ç         mask = self._gaussian_highpass(rows, cols, crow, ccol, radius)
        mask = np.stack([mask, mask], axis=2)
        
        # åºç¨é«éæ»¤æ³        high_freq = dft * mask
        
        # éåæ        sharpened = self._compute_idft(dft + amount * high_freq)
        
        return np.uint8(np.clip(sharpened, 0, 255))
    
    def _laplacian_frequency(self, image, **kwargs):
        """é¢åLaplacianå¢å¼º"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # è®¡ç®DFT
        dft, _ = self._compute_dft(gray)
        
        rows, cols = dft.shape[:2]
        crow, ccol = rows // 2, cols // 2
        
        # åå»ºLaplacianæ»¤æ³¢å        H = np.zeros((rows, cols), np.float32)
        for u in range(rows):
            for v in range(cols):
                D = np.sqrt((u - crow)**2 + (v - ccol)**2)
                H[u, v] = -4 * np.pi**2 * D**2
        
        # å½ä¸å        H = H / np.max(np.abs(H))
        
        # åºç¨æ»¤æ³¢å        H = np.stack([H, H], axis=2)
        filtered_dft = dft * H
        
        # éåæ        enhanced = self._compute_idft(filtered_dft)
        
        # ä¸åå¾ç¸å        result = np.float32(gray) + enhanced
        
        return np.uint8(np.clip(result, 0, 255))
    
    def _highboost_filter(self, image, A=1.5, **kwargs):
        """é«æåæ»¤æ³""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # æ¨¡ç³å¾å
        blurred = cv2.GaussianBlur(gray, (5, 5), 2)
        
        # è®¡ç®æ©è½
        mask = np.float32(gray) - np.float32(blurred)
        
        # é«æå        result = np.float32(gray) + A * mask
        
        return np.uint8(np.clip(result, 0, 255))
    
    def noise_reduction_freq(self, image, noise_type='periodic', **kwargs):
        """
        é¢åéåª
        
        Args:
            image: è¾å¥å¾å
            noise_type: åªå£°ç±»å ('periodic', 'random')
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # è®¡ç®DFT
        dft, spectrum = self._compute_dft(gray)
        
        if noise_type == 'periodic':
            # é·æ³¢æ»¤æ³¢å¨å»é¤å¨ææ§åªå£            return self._notch_filter(dft, **kwargs)
        else:
            # ä½¿ç¨ä½éæ»¤æ³¢å¨
            cutoff = kwargs.get('cutoff', 50)
            filtered_dft, _ = self.apply_filter(
                dft, 'butterworth_lowpass', cutoff
            )
            return np.uint8(np.clip(self._compute_idft(filtered_dft), 0, 255))
    
    def _notch_filter(self, dft, notch_points=None, radius=5):
        """é·æ³¢æ»¤æ³¢å""
        rows, cols = dft.shape[:2]
        mask = np.ones((rows, cols), np.float32)
        
        if notch_points is None:
            # èªå¨æ£æµåªå£°é¢ç            spectrum = self._compute_spectrum(dft)
            # æ¾å°é¢è°±ä¸­çå°å³°ï¼å¨ææ§åªå£°ï¼
            # è¿éç®åå¤çï¼å®éåºè¯¥ä½¿ç¨å³°å¼æ£æµç®æ³            crow, ccol = rows // 2, cols // 2
            notch_points = [(crow + 50, ccol), (crow - 50, ccol)]
        
        # åå»ºé·æ³¢
        for point in notch_points:
            y, x = int(point[0]), int(point[1])
            cv2.circle(mask, (x, y), radius, 0, -1)
        
        # åºç¨æ©ç 
        mask = np.stack([mask, mask], axis=2)
        filtered_dft = dft * mask
        
        return np.uint8(np.clip(self._compute_idft(filtered_dft), 0, 255))
    
    def _visualize_frequency_results(self, result):
        """å¯è§åé¢åå¤çç»æ""
        images = []
        titles = []
        
        if result['spectrum'] is not None:
            images.append(result['spectrum'])
            titles.append('é¢è°±')
        
        if result.get('filter_mask') is not None:
            images.append(result['filter_mask'])
            titles.append('æ»¤æ³¢å)
        
        if result.get('filtered_spectrum') is not None:
            images.append(result['filtered_spectrum'])
            titles.append('æ»¤æ³¢åé¢è°)
        
        if result.get('filtered_image') is not None:
            images.append(result['filtered_image'])
            titles.append('æ»¤æ³¢ç»æ')
        
        # åå»ºæ¼æ¥å¾å
        if len(images) >= 2:
            # è°æ´å¤§å°ä¸è            h, w = images[0].shape[:2]
            resized = [cv2.resize(img, (w, h)) for img in images]
            
            # æ¨ªåæ¼æ¥
            visualization = np.hstack(resized)
            
            # å¦ææ¯ç°åº¦å¾ï¼è½¬ä¸ºBGR
            if len(visualization.shape) == 2:
                visualization = cv2.cvtColor(visualization, cv2.COLOR_GRAY2BGR)
            
            return visualization
        
        return result['original']


class WaveletProcessor:
    """å°æ³¢åæ¢å¤çå""
    
    def __init__(self):
        """åå§åå¤çå¨"""
        pass
    
    def dwt2(self, image, wavelet='haar'):
        """
        äºç»´ç¦»æ£å°æ³¢åæ¢
        
        Args:
            image: è¾å¥å¾å
            wavelet: å°æ³¢ç±»å
        """
        from scipy import signal
        
        # è·åå°æ³¢æ»¤æ³¢å        if wavelet == 'haar':
            h = np.array([1/np.sqrt(2), 1/np.sqrt(2)])
            g = np.array([-1/np.sqrt(2), 1/np.sqrt(2)])
        else:
            # ä½¿ç¨db4å°æ³¢
            h = np.array([-0.0106, 0.0329, 0.0308, -0.1870, 
                         -0.0280, 0.6309, 0.7148, 0.2304])
            g = np.array([-0.2304, 0.7148, -0.6309, -0.0280, 
                         0.1870, 0.0308, -0.0329, -0.0106])
        
        # è¡åæ        temp = np.zeros_like(image, dtype=np.float32)
        for i in range(image.shape[0]):
            temp[i, ::2] = signal.convolve(image[i], h, mode='same')[::2]
            temp[i, 1::2] = signal.convolve(image[i], g, mode='same')[::2]
        
        # ååæ        result = np.zeros_like(image, dtype=np.float32)
        for j in range(image.shape[1]):
            result[::2, j] = signal.convolve(temp[:, j], h, mode='same')[::2]
            result[1::2, j] = signal.convolve(temp[:, j], g, mode='same')[::2]
        
        # åè§£ä¸ºåä¸ªå­å¸        h_half = image.shape[0] // 2
        w_half = image.shape[1] // 2
        
        ll = result[:h_half, :w_half]      # è¿ä¼¼
        lh = result[:h_half, w_half:]      # æ°´å¹³ç»è
        hl = result[h_half:, :w_half]      # åç´ç»è
        hh = result[h_half:, w_half:]      # å¯¹è§ç»è
        
        return ll, lh, hl, hh
    
    def idwt2(self, ll, lh, hl, hh, wavelet='haar'):
        """äºç»´éç¦»æ£å°æ³¢åæ""
        # éå»ºå¾å
        h, w = ll.shape
        result = np.zeros((h*2, w*2), dtype=np.float32)
        
        result[:h, :w] = ll
        result[:h, w:] = lh
        result[h:, :w] = hl
        result[h:, w:] = hh
        
        return result
    
    def denoise(self, image, threshold=30):
        """å°æ³¢å»åª"""
        # å°æ³¢åè§£
        ll, lh, hl, hh = self.dwt2(image)
        
        # éå¼å¤çç»èç³»æ        lh[np.abs(lh) < threshold] = 0
        hl[np.abs(hl) < threshold] = 0
        hh[np.abs(hh) < threshold] = 0
        
        # éå»º
        denoised = self.idwt2(ll, lh, hl, hh)
        
        return np.uint8(np.clip(denoised, 0, 255))
