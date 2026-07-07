import cv2
import numpy as np
import os
from PIL import Image, ImageDraw, ImageFont
import platform
from datetime import datetime
import time
from concurrent.futures import ThreadPoolExecutor, as_completed


def auto_resize_template(img, max_template_size=400):
    h, w = img.shape
    max_dim = max(h, w)
    if max_dim <= max_template_size:
        return img
    scale = max_template_size / max_dim
    new_w = int(w * scale)
    new_h = int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    print(f"   自动缩放模板：{img.shape} -> {resized.shape}")
    return resized


def extract_part_from_template(img, class_name, margin=5, max_template_size=400,
                                save_extracted=False, save_dir="extracted_templates",
                                debug_mode=False):
    print(f"🔍 正在智能提取{class_name}的零件区域...")

    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    print(f"   OTSU自动计算的最佳阈值：{_}")

    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        print(f"⚠️ 警告：未检测到任何轮廓，将自动缩小原始图像")
        return auto_resize_template(img, max_template_size)

    print(f"   共检测到{len(contours)}个轮廓")

    min_area_percent = 0.01
    max_area_percent = 95.0
    min_aspect_ratio = 0.01
    max_aspect_ratio = 50.0

    img_area = img.shape[0] * img.shape[1]
    valid_contours = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        area_percent = (area / img_area) * 100
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = float(w) / h if h > 0 else 0

        if (min_area_percent < area_percent < max_area_percent and
            min_aspect_ratio < aspect_ratio < max_aspect_ratio):
            valid_contours.append((cnt, area))

    if not valid_contours:
        print(f"⚠️ 警告：未找到符合条件的轮廓，将使用最大的轮廓")
        largest_contour = max(contours, key=cv2.contourArea)
        largest_area = cv2.contourArea(largest_contour)
    else:
        valid_contours.sort(key=lambda x: x[1], reverse=True)
        largest_contour = valid_contours[0][0]
        largest_area = valid_contours[0][1]

    print(f"   选择最大轮廓，面积：{largest_area:.0f}像素")

    x, y, w, h = cv2.boundingRect(largest_contour)
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(img.shape[1], x + w + margin)
    y2 = min(img.shape[0], y + h + margin)

    cropped = img[y1:y2, x1:x2]
    print(f"   裁剪成功，原始尺寸：{img.shape} -> 裁剪后：{cropped.shape}")

    resized = auto_resize_template(cropped, max_template_size)

    if save_extracted:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"{class_name}_extracted.png")
        cv2.imencode('.png', resized)[1].tofile(save_path)
        print(f"💾 已保存提取后的模板：{save_path}，最终尺寸：{resized.shape}")

    if debug_mode:
        debug_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(debug_img, [largest_contour], -1, (0, 0, 255), 2)
        cv2.rectangle(debug_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        cv2.imshow(f"模板{class_name} - 原始图像", cv2.resize(img, (400, 400)))
        cv2.imshow(f"模板{class_name} - 二值化图像", cv2.resize(binary, (400, 400)))
        cv2.imshow(f"模板{class_name} - 提取结果", cv2.resize(resized, (200, 200)))
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return resized


def rotate_image(image, angle, border_value=255):
    h, w = image.shape
    center = (w / 2, h / 2)

    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]

    rotated = cv2.warpAffine(image, M, (new_w, new_h),
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=border_value)

    return rotated, (int((new_w - w) / 2), int((new_h - h) / 2), w, h)
