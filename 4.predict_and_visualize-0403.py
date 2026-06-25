# -*- coding: utf-8 -*-
"""
光谱分类预测与可视化示例 (增强版)
===============================

功能：
1. **自动波长读取**：从白板文件中提取波纹配置。
2. **掩膜高亮 (Mask Highlight)**：在图中用颜色标注出参与计算的“亮色”像素。
3. **彻底修复 IndexError**：采用稳健的 Numpy 矩阵运算。
4. **吸光度转换**：A = log10(白板 / 样品)。
5. **双模式支持**：提供“全局自动分割”与“手动交互框选”。
"""

import numpy as np
import pandas as pd
import cv2
import spectral
import joblib
import matplotlib.pyplot as plt
import os
import matplotlib.patches as mpatches
from sklearn.preprocessing import FunctionTransformer
from SpectrumAnalyse import snv

# ==========================================
# 1. 参数配置
# ==========================================
# 模型保存路径
MODEL_PATH = rf'D:\SYSU\VSC\spectral_data_analysis\SpectralAnalysis\best_svm_model.pkl'
# SCALER_PATH = rf'D:\SYSU\VSC\spectral_data_analysis\SpectralAnalysis\standard_scaler.pkl'
# 白板数据路径
WHITE_REF_PATH = rf'D:\SYSU\VSC\spectral_data_analysis\SpectralExtraction\white_reference.csv'
# 待测试的高光谱图像 (HDR格式)
TEST_IMAGE_PATH = rf'D:\hyperspectral_image\Type2\0_20260121_105934\ENVI_cube_20260121_105934.hdr'

# ==========================================
# 2. 核心处理类
# ==========================================

class SpectralPredictor:
    def __init__(self, model_p, white_ref_p):
        print(f"Loading Models: {os.path.basename(model_p)}...")
        self.model = joblib.load(model_p)
        # self.scaler = joblib.load(scaler_p)
        
        # 自动读取波长
        white_df = pd.read_csv(white_ref_p, index_col=0)
        self.train_wavelengths = [float(w) for w in white_df.columns]
        self.white_mean = white_df.mean().values
        print(f"✓ Automatic wavelength detection: {len(self.train_wavelengths)} bands identified.")

    def find_best_bands(self, hdr_wavelengths):
        """
        匹配 HDR 图像中最接近训练配置的波段索引
        """
        indices = []
        for w in self.train_wavelengths:
            idx = np.argmin(np.abs(np.array(hdr_wavelengths) - w))
            indices.append(idx)
        return indices
    


#预测阈值分割淹没——————————————————————————————————————————————————————————————————————————————————
    def segment_and_predict(self, msi_array, roi_coords, band_indices, threshold=25):
        """
        ROI 内目标提取与分类
        """
        x, y, w, h = roi_coords
        roi_data = msi_array[y:y+h, x:x+w, :]
        
        # 使用中间频率波段进行分割
        # segment_band = roi_data[:, :, band_indices[len(band_indices)//2]]


        #阈值分割参数————————————————————————————————————————————————————————————————————————————————————————
        segment_band = roi_data[:, :, 2]
        # 归一化并二值化
        mi, ma = segment_band.min(), segment_band.max()
        img_8bit = ((segment_band - mi) / (ma - mi + 1e-6) * 255).astype(np.uint8)
        _, mask = cv2.threshold(img_8bit, threshold, 255, cv2.THRESH_BINARY)
        
        # 形态学处理
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask_bool = mask.astype(bool)
        
        if np.sum(mask_bool) < 5: 
            return None
        
        # 提取平均光谱 (强制转换为 numpy 数组以防索引报错)
        selected_bands_data = np.array(roi_data[:, :, band_indices])
        avg_spectrum = np.mean(selected_bands_data[mask_bool], axis=0)
        
        # 计算吸光度并预测
        absorbance = np.log10(self.white_mean / (avg_spectrum + 1e-6))
        #反射率 
        # absorbance =  avg_spectrum + 1e-6 /（self.white_mean + 1e-6)


        # snv_transformer = FunctionTransformer(snv, validate=False)
        # absorbance = snv(absorbance.reshape(1, -1))
        # absorbance_scaled = self.scaler.transform(absorbance)
        prediction = self.model.predict(absorbance.reshape(1, -1))[0]
        
        return {
            'label': prediction,
            'mask': mask_bool, # 返回掩膜用于高亮显示
            'coords': (x, y, w, h)
        }

# ==========================================
# 3. 主程序入口
# ==========================================

def main():
    # 环境设置
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False

    predictor = SpectralPredictor(MODEL_PATH, WHITE_REF_PATH)
    
    print(f"Reading HSI: {os.path.basename(TEST_IMAGE_PATH)}...")
    img_obj = spectral.open_image(TEST_IMAGE_PATH)
    hdr_wavelengths = img_obj.bands.centers
    band_indices = predictor.find_best_bands(hdr_wavelengths)
    
    # 加载为 Numpy 数组
    msi_array = img_obj.load()
    rows, cols, _ = msi_array.shape

    # 准备可视化底图
    display_band_idx = band_indices[len(band_indices)//2]
    display_img = np.array(msi_array[:, :, display_band_idx])
    mi, ma = display_img.min(), display_img.max()
    display_img_8bit = ((display_img - mi) / (ma - mi + 1e-6) * 255).astype(np.uint8)
    display_rgb = cv2.cvtColor(display_img_8bit, cv2.COLOR_GRAY2RGB)

    print("\n[模式选择]")
    print("1. 全局分割 (处理整幅图)")
    print("2. 交互式选择 (手动框选目标)")
    choice = '2'
    rois = []
    mode_name = ""
    if choice == '1':
        rois.append((0, 0, cols, rows))
        mode_name = "Global"
    else:
        print("\n提示: 拖动鼠标框选目标，按 ENTER 确认，按 ESC 开始分析。")
        cv2.namedWindow('Selection', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Selection', 1000, 700)
        selected = cv2.selectROIs('Selection', display_rgb)
        cv2.destroyAllWindows()
        rois = selected
        mode_name = "Manual"

    # 执行检测与遮罩上色
    result_overlay = display_rgb.copy()
    
    print("Running Inference & Masking...")
    detected_items = []
    for i, r in enumerate(rois):
        result = predictor.segment_and_predict(msi_array, r, band_indices)
        if result:
            detected_items.append(result)
            x, y, w, h = result['coords']
            mask = result['mask']
            
            # 在 overlay 图上将对应的 mask 区域染成半透明亮色 (荧光绿)
            mask_color = [0, 255, 0] # 荧光绿
            roi_slice = result_overlay[y:y+h, x:x+w]
            roi_slice[mask] = (roi_slice[mask] * 0.5 + np.array(mask_color) * 0.5).astype(np.uint8)

    # 最终绘图
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(result_overlay)
    
    class_colors = {}
    color_cycle = ['#FF0000', '#00FF00', '#0000FF', '#FFFF33', '#FF00FF', '#00FFFF']

    for i, result in enumerate(detected_items):
        lbl = result['label']
        x, y, w, h = result['coords']
        
        if lbl not in class_colors:
            class_colors[lbl] = color_cycle[len(class_colors) % len(color_cycle)]
        color = class_colors[lbl]
        
        rect = mpatches.Rectangle((x, y), w, h, linewidth=2, edgecolor=color, facecolor='none')
        ax.add_patch(rect)
        ax.text(x, y-10, str(lbl), color='white', backgroundcolor=color, fontsize=10, weight='bold')

    if class_colors:
        patches = [mpatches.Patch(color=c, label=str(l)) for l, c in class_colors.items()]
        plt.legend(handles=patches, title="检测类别", loc='upper right')

    plt.title(f"HSI Classification Results ({mode_name}) - Highlighting Masked Pixels")
    plt.axis('off')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
