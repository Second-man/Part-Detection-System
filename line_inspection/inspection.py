import cv2
import numpy as np
import os
from PIL import Image, ImageDraw, ImageFont
import platform
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

class TemplateMatcher:
    def __init__(self, threshold=0.7, method=cv2.TM_CCOEFF_NORMED, 
                 auto_extract_template=True, save_extracted=True,
                 max_template_size=400,
                 use_mask=False,
                 strict_extraction=False, debug_mode=False,
                 nms_overlap_thresh=0.2,
                 max_center_distance=10,
                 enable_cross_class_nms=True,
                 cross_class_overlap_thresh=0.50,
                 cross_class_center_distance=15):
        """
        初始化模板匹配器（针对大零件和小零件优化）
        """
        self.threshold = threshold
        self.method = method
        self.auto_extract_template = auto_extract_template
        self.save_extracted = save_extracted
        self.max_template_size = max_template_size
        self.use_mask = use_mask
        self.strict_extraction = strict_extraction
        self.debug_mode = debug_mode
        self.nms_overlap_thresh = nms_overlap_thresh
        self.max_center_distance = max_center_distance
        self.enable_cross_class_nms = enable_cross_class_nms
        self.cross_class_overlap_thresh = cross_class_overlap_thresh
        self.cross_class_center_distance = cross_class_center_distance
        self.templates = {}
        self.template_masks = {}

    def extract_part_from_template(self, img, class_name, margin=5):  # 增加边距，确保提取完整
        """
        增强版智能零件提取（解决大零件提取不完整问题）
        """
        print(f"🔍 正在智能提取{class_name}的零件区域...")
        
        _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        print(f"   OTSU自动计算的最佳阈值：{_}")
        
        kernel = np.ones((3, 3), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            print(f"⚠️ 警告：未检测到任何轮廓，将自动缩小原始图像")
            return self.auto_resize_template(img)
        
        print(f"   共检测到{len(contours)}个轮廓")
        
        # 更宽松的过滤条件，适合大零件
        min_area_percent = 0.01
        max_area_percent = 95.0  # 增加最大面积百分比
        min_aspect_ratio = 0.01  # 降低最小长宽比，适合细长零件
        max_aspect_ratio = 50.0  # 增加最大长宽比，适合细长零件
        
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
        
        resized = self.auto_resize_template(cropped)
        
        if self.save_extracted:
            extracted_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extracted_templates")
            os.makedirs(extracted_dir, exist_ok=True)
            save_path = os.path.join(extracted_dir, f"{class_name}_extracted.png")
            cv2.imencode('.png', resized)[1].tofile(save_path)
            print(f"💾 已保存提取后的模板：{save_path}，最终尺寸：{resized.shape}")
        
        if self.debug_mode:
            debug_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            cv2.drawContours(debug_img, [largest_contour], -1, (0, 0, 255), 2)
            cv2.rectangle(debug_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            cv2.imshow(f"模板{name} - 原始图像", cv2.resize(img, (400, 400)))
            cv2.imshow(f"模板{name} - 二值化图像", cv2.resize(binary, (400, 400)))
            cv2.imshow(f"模板{name} - 提取结果", cv2.resize(resized, (200, 200)))
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
        return resized

    def auto_resize_template(self, img):
        """自动将模板缩放到最大允许尺寸"""
        h, w = img.shape
        max_dim = max(h, w)
        
        if max_dim <= self.max_template_size:
            return img
        
        scale = self.max_template_size / max_dim
        new_w = int(w * scale)
        new_h = int(h * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        print(f"   自动缩放模板：{img.shape} -> {resized.shape}")
        return resized

    def load_templates(self, template_paths):
        """加载所有类别模板"""
        for name, path in template_paths.items():
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"无法加载模板：{path}")
            
            print(f"\n📄 正在处理模板：{name}，原始尺寸：{img.shape}")
            
            if self.auto_extract_template:
                img = self.extract_part_from_template(img, name)
            else:
                img = self.auto_resize_template(img)
            
            if self.use_mask:
                _, mask = cv2.threshold(img, 250, 255, cv2.THRESH_BINARY_INV)
                mask_pixels = img[mask == 255]
                if len(mask_pixels) < 10 or np.var(mask_pixels) < 10:
                    print(f"⚠️ 警告：模板{name}的有效区域方差过小，关闭掩码匹配")
                    mask = None
            else:
                mask = None
            
            self.templates[name] = img
            self.template_masks[name] = mask
            print(f"✅ 加载模板成功：{name}，最终尺寸：{img.shape}")

    def preprocess(self, image):
        """
        增强版图像预处理（针对低纹理小零件优化）
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # 轻微模糊去噪
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # 增强对比度（针对低纹理零件）
        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        equalized = clahe.apply(blurred)
        
        # 边缘增强（针对螺母和垫片的边缘特征）
        edges = cv2.Canny(equalized, 50, 150)
        enhanced = cv2.addWeighted(equalized, 0.7, edges, 0.3, 0)
        
        normalized = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)
        
        return normalized

    def non_max_suppression_advanced(self, boxes, scores, template_hw=None):
        """
        高级非极大值抑制（自适应中心距离，按模板尺寸比例）
        template_hw: (h, w) 当前类别模板尺寸，用于计算自适应距离
        """
        if len(boxes) == 0:
            return [], []
        
        boxes = np.array(boxes, dtype="float")
        pick = []
        
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        
        area = (x2 - x1 + 1) * (y2 - y1 + 1)
        
        scores = np.array(scores)
        scores[np.isinf(scores)] = 1.0
        scores[np.isnan(scores)] = 0.0
        
        if template_hw is not None:
            th, tw = template_hw
            min_dim = min(th, tw)
            adaptive_dist = max(3, min_dim * 0.10)
        else:
            adaptive_dist = 5
        
        idxs = np.argsort(scores)
        
        while len(idxs) > 0:
            last = len(idxs) - 1
            i = idxs[last]
            pick.append(i)
            
            xx1 = np.maximum(x1[i], x1[idxs[:last]])
            yy1 = np.maximum(y1[i], y1[idxs[:last]])
            xx2 = np.minimum(x2[i], x2[idxs[:last]])
            yy2 = np.minimum(y2[i], y2[idxs[:last]])
            
            w = np.maximum(0, xx2 - xx1 + 1)
            h = np.maximum(0, yy2 - yy1 + 1)
            overlap = (w * h) / area[idxs[:last]]
            
            dx = cx[i] - cx[idxs[:last]]
            dy = cy[i] - cy[idxs[:last]]
            distance = np.sqrt(dx**2 + dy**2)
            
            to_delete = np.where((overlap > self.nms_overlap_thresh) | 
                                (distance < adaptive_dist))[0]
            
            idxs = np.delete(idxs, np.concatenate(([last], to_delete)))
        
        return boxes[pick].astype("int"), [scores[i] for i in pick]

    def _merge_colinear(self, results):
        """
        合并同一零件因分段产生的多个检测框
        放宽条件：降低同轴重叠要求+允许端对端小间隙合并+距离兜底
        """
        if len(results) <= 1:
            return results
        
        merged = []
        used = [False] * len(results)
        
        for i in range(len(results)):
            if used[i]:
                continue
            
            cls_i, x1, y1, x2, y2, score = results[i]
            wi, hi = x2 - x1, y2 - y1
            
            for j in range(i + 1, len(results)):
                if used[j]:
                    continue
                cls_j, x1j, y1j, x2j, y2j, score_j = results[j]
                
                if cls_i != cls_j:
                    continue
                
                wj, hj = x2j - x1j, y2j - y1j
                min_dim = min(min(wi, hi), min(wj, hj))
                
                ox1, oy1 = max(x1, x1j), max(y1, y1j)
                ox2, oy2 = min(x2, x2j), min(y2, y2j)
                x_ov = max(0, ox2 - ox1)
                y_ov = max(0, oy2 - oy1)
                
                w_min = min(wi, wj)
                h_min = min(hi, hj)
                x_ov_r = x_ov / max(w_min, 1)
                y_ov_r = y_ov / max(h_min, 1)
                
                x_gap = max(0, max(x1, x1j) - min(x2, x2j))
                y_gap = max(0, max(y1, y1j) - min(y2, y2j))
                
                cx_i, cy_i = (x1 + x2) / 2, (y1 + y2) / 2
                cx_j, cy_j = (x1j + x2j) / 2, (y1j + y2j) / 2
                center_dist = np.sqrt((cx_i - cx_j)**2 + (cy_i - cy_j)**2)
                
                GAP_TOLERANCE = 3
                ADAPTIVE_DIST = max(4, min_dim * 0.2)
                
                should_merge = False
                # 水平共线（同一行）：x方向有重叠 且 y方向重叠或间隙小
                if y_ov_r > 0.6 and (x_ov > 0 or x_gap <= GAP_TOLERANCE):
                    should_merge = True
                # 垂直共线（同一列）：y方向有重叠 且 x方向重叠或间隙小
                elif x_ov_r > 0.6 and (y_ov > 0 or y_gap <= GAP_TOLERANCE):
                    should_merge = True
                # 中心距离兜底：同类框距离很近（同一零件相邻分段）
                elif center_dist < ADAPTIVE_DIST:
                    should_merge = True
                
                if should_merge:
                    x1, y1 = min(x1, x1j), min(y1, y1j)
                    x2, y2 = max(x2, x2j), max(y2, y2j)
                    score = max(score, score_j)
                    used[j] = True
            
            merged.append((cls_i, x1, y1, x2, y2, score))
        
        if len(merged) < len(results):
            print(f"   🔗 合并分段检测：{len(results)} -> {len(merged)}")
        
        return merged

    def cross_class_non_max_suppression(self, all_results):
        """
        跨类别非极大值抑制（对称IoU + 自适应中心距离）
        """
        if len(all_results) == 0:
            return []
        
        print(f"\n🔄 正在执行跨类别去重，原始检测数量：{len(all_results)}")
        
        boxes = np.array([[r[1], r[2], r[3], r[4]] for r in all_results], dtype="float")
        scores = np.array([r[5] for r in all_results], dtype="float")
        classes = np.array([r[0] for r in all_results])
        
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        bw = x2 - x1
        bh = y2 - y1
        
        area = (x2 - x1 + 1) * (y2 - y1 + 1)
        
        idxs = np.argsort(scores)
        pick = []
        
        while len(idxs) > 0:
            last = len(idxs) - 1
            i = idxs[last]
            pick.append(i)
            
            xx1 = np.maximum(x1[i], x1[idxs[:last]])
            yy1 = np.maximum(y1[i], y1[idxs[:last]])
            xx2 = np.minimum(x2[i], x2[idxs[:last]])
            yy2 = np.minimum(y2[i], y2[idxs[:last]])
            
            w = np.maximum(0, xx2 - xx1 + 1)
            h = np.maximum(0, yy2 - yy1 + 1)
            inter = w * h
            
            iou = inter / (area[i] + area[idxs[:last]] - inter + 1e-6)
            
            dx = cx[i] - cx[idxs[:last]]
            dy = cy[i] - cy[idxs[:last]]
            center_dist = np.sqrt(dx**2 + dy**2)
            
            max_dim = max(bw[i], bh[i])
            adaptive_dist = max(10, max_dim * 0.5)
            
            to_delete = np.where((iou > self.cross_class_overlap_thresh) | 
                                (center_dist < self.cross_class_center_distance))[0]
            
            idxs = np.delete(idxs, np.concatenate(([last], to_delete)))
        
        filtered_results = []
        for i in pick:
            filtered_results.append((
                classes[i],
                int(boxes[i][0]),
                int(boxes[i][1]),
                int(boxes[i][2]),
                int(boxes[i][3]),
                scores[i]
            ))
        
        print(f"✅ 跨类别去重完成，保留检测数量：{len(filtered_results)}，去除了{len(all_results) - len(filtered_results)}个重复检测")
        
        return filtered_results

    def _remove_contained_large_boxes(self, results):
        """
        若大框完全包含小框且面积≥小框×2，删除大框（保留更精确的小框）
        紧凑场景下避免误删相邻零件的部分重叠
        """
        if len(results) <= 1:
            return results
        
        to_remove = set()
        for i in range(len(results)):
            if i in to_remove:
                continue
            x1_i, y1_i, x2_i, y2_i = results[i][1], results[i][2], results[i][3], results[i][4]
            score_i = results[i][5]
            area_i = max(1, (x2_i - x1_i) * (y2_i - y1_i))
            
            for j in range(i + 1, len(results)):
                if j in to_remove:
                    continue
                x1_j, y1_j, x2_j, y2_j = results[j][1], results[j][2], results[j][3], results[j][4]
                score_j = results[j][5]
                area_j = max(1, (x2_j - x1_j) * (y2_j - y1_j))
                
                i_in_j = (x1_i >= x1_j and y1_i >= y1_j and x2_i <= x2_j and y2_i <= y2_j)
                j_in_i = (x1_j >= x1_i and y1_j >= y1_i and x2_j <= x2_i and y2_j <= y2_i)
                
                if i_in_j and not j_in_i:
                    if area_j >= area_i * 2:
                        to_remove.add(j)
                elif j_in_i and not i_in_j:
                    if area_i >= area_j * 2:
                        to_remove.add(i)
                elif i_in_j and j_in_i:
                    if score_i >= score_j:
                        to_remove.add(j)
                    else:
                        to_remove.add(i)
        
        if to_remove:
            print(f"   🗑️ 移除完全包含的大框：{len(to_remove)} 个")
        
        return [r for i, r in enumerate(results) if i not in to_remove]

    def rotate_image(self, image, angle, border_value=255):
        """旋转图像"""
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

    def _find_peaks(self, response, threshold, min_distance=5, kernel=None):
        response = response.astype(np.float32)
        if kernel is None:
            kernel_size = 2 * min_distance + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        dilated = cv2.dilate(response, kernel)
        peak_mask = (response == dilated) & (response >= threshold)
        ys, xs = np.where(peak_mask)
        scores = response[ys, xs]
        return list(zip(xs, ys, scores))

    def _single_pass_detect(self, image, scales, angles, threshold_override=None, rotated_cache=None):
        effective_threshold = threshold_override if threshold_override is not None else self.threshold
        processed = self.preprocess(image)
        img_h, img_w = processed.shape
        all_boxes = []
        all_scores = []
        all_classes = []

        cpu_count = os.cpu_count() or 4
        templates_items = list(self.templates.items())
        masks_dict = self.template_masks
        has_cache = rotated_cache is not None

        for class_name, template in templates_items:
            h, w = template.shape
            mask = masks_dict.get(class_name)

            if h > img_h or w > img_w:
                continue

            min_peak_dist = max(3, min(h, w) // 8)
            kernel_size = 2 * min_peak_dist + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))

            class_cache = rotated_cache.get(class_name, {}) if has_cache else {}

            for scale in scales:
                scaled_img = cv2.resize(processed, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

                if scaled_img.shape[0] < h or scaled_img.shape[1] < w:
                    continue

                if len(angles) >= 4 and cpu_count > 1:
                    n_workers = min(cpu_count, len(angles))
                    with ThreadPoolExecutor(max_workers=n_workers) as executor:
                        future_to_angle = {
                            executor.submit(
                                self._process_one_angle,
                                scaled_img, class_name, template, mask,
                                angle, effective_threshold, scale,
                                class_cache if has_cache else None,
                                min_peak_dist, kernel
                            ): angle
                            for angle in angles
                        }
                        for future in as_completed(future_to_angle):
                            b, s, c = future.result()
                            all_boxes.extend(b)
                            all_scores.extend(s)
                            all_classes.extend(c)
                else:
                    for angle in angles:
                        b, s, c = self._process_one_angle(
                            scaled_img, class_name, template, mask,
                            angle, effective_threshold, scale,
                            class_cache if has_cache else None,
                            min_peak_dist, kernel
                        )
                        all_boxes.extend(b)
                        all_scores.extend(s)
                        all_classes.extend(c)

        return all_boxes, all_scores, all_classes

    def _process_one_angle(self, scaled_img, class_name, template, mask,
                           angle, effective_threshold, scale,
                           class_cache, min_peak_dist, kernel):
        cv2.setNumThreads(1)
        cached = class_cache.get(angle) if class_cache is not None else None
        if cached is not None:
            rotated_template, rotated_mask = cached
        else:
            rotated_template, _ = self.rotate_image(template, angle)
            rotated_mask = None
            if self.use_mask and mask is not None:
                rotated_mask, _ = self.rotate_image(mask, angle, border_value=0)

        if (rotated_template.shape[0] > scaled_img.shape[0] or
            rotated_template.shape[1] > scaled_img.shape[1]):
            return [], [], []

        if self.use_mask and rotated_mask is not None:
            try:
                res = cv2.matchTemplate(scaled_img, rotated_template, self.method, mask=rotated_mask)
            except cv2.error:
                res = cv2.matchTemplate(scaled_img, rotated_template, self.method)
        else:
            res = cv2.matchTemplate(scaled_img, rotated_template, self.method)

        res = np.nan_to_num(res, nan=0.0, posinf=1.0, neginf=0.0)
        peaks = self._find_peaks(res, effective_threshold, min_peak_dist, kernel)

        tw, th = rotated_template.shape[1], rotated_template.shape[0]
        local_boxes = []
        local_scores = []
        local_classes = []

        if len(peaks) == 0:
            fallback_locs = np.where(res >= effective_threshold)
            for pt in zip(*fallback_locs[::-1]):
                _x, _y = pt[0], pt[1]
                local_boxes.append([int(_x / scale), int(_y / scale),
                                    int((_x + tw) / scale), int((_y + th) / scale)])
                local_scores.append(float(res[_y, _x]))
                local_classes.append(class_name)
        else:
            for x, y, score in peaks:
                local_boxes.append([int(x / scale), int(y / scale),
                                    int((x + tw) / scale), int((y + th) / scale)])
                local_scores.append(score)
                local_classes.append(class_name)

        return local_boxes, local_scores, local_classes

    def detect(self, image, 
            scales=[1.0],  # 扩展尺度范围
            angles=[0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 
                    190, 200, 210, 220, 230, 240, 250, 260, 270, 280, 290, 300, 310, 320, 330, 340, 350],
            max_iterations=2):  
        """
        迭代检测函数：首轮高阈值保证精度，后续遮罩轮次适当降低阈值恢复漏检
        """
        cv2.setNumThreads(1)
        t_precomp = time.time()
        print("\n🔄 正在预计算旋转模板...")
        rotated_cache = {}
        for class_name, template in self.templates.items():
            mask = self.template_masks[class_name]
            angle_cache = {}
            for angle in angles:
                rotated, _ = self.rotate_image(template, angle)
                rot_mask = None
                if mask is not None:
                    rot_mask, _ = self.rotate_image(mask, angle, border_value=0)
                angle_cache[angle] = (rotated, rot_mask)
            rotated_cache[class_name] = angle_cache
        print(f"   ⏱ 预计算耗时：{time.time() - t_precomp:.2f}s")

        if self.debug_mode:
            cv2.imshow("预处理后的测试图像", cv2.resize(self.preprocess(image), (800, 600)))
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        all_nms_results = []  # 所有迭代的NMS结果累积
        
        for iteration in range(max_iterations):
            # 首轮用原始阈值保证精度，后续轮次适度降低阈值恢复被遮挡零件
            if iteration == 0:
                current_threshold = self.threshold
                work_img = image
            else:
                current_threshold = max(0.67, self.threshold - 0.03)
                # 将已检测到的零件区域遮罩为背景色
                work_img = image.copy()
                mask_layer = np.ones(image.shape[:2], dtype=np.uint8) * 255
                for res in all_nms_results:
                    x1, y1, x2, y2 = res[1], res[2], res[3], res[4]
                    margin = 2  # 缩小遮罩边距，减少对相邻零件的误遮
                    mx1 = max(0, x1 + margin)
                    my1 = max(0, y1 + margin)
                    mx2 = min(mask_layer.shape[1], x2 - margin)
                    my2 = min(mask_layer.shape[0], y2 - margin)
                    if mx2 > mx1 and my2 > my1:
                        mask_layer[my1:my2, mx1:mx2] = 0
                
                if len(image.shape) == 3:
                    for c in range(3):
                        work_img[:,:,c] = np.where(mask_layer == 0, 200, work_img[:,:,c])
                else:
                    work_img = np.where(mask_layer == 0, 200, work_img).astype(np.uint8)
            
            print(f"\n{'='*40}")
            print(f"第 {iteration+1} 轮检测（阈值={current_threshold:.2f}）...")
            print(f"{'='*40}")
            
            t_match = time.time()
            all_boxes, all_scores, all_classes = self._single_pass_detect(work_img, scales, angles, current_threshold, rotated_cache)
            print(f"   ⏱ 匹配耗时：{time.time() - t_match:.2f}s，初步检测到{len(all_boxes)}个候选框")
            
            if len(all_boxes) == 0:
                print("本轮未检测到新候选框，停止迭代")
                break
            
            # 第一步：类内去重
            iter_results = []
            for class_name in self.templates.keys():
                class_indices = [i for i, c in enumerate(all_classes) if c == class_name]
                if not class_indices:
                    continue
                
                class_boxes = [all_boxes[i] for i in class_indices]
                class_scores = [all_scores[i] for i in class_indices]
                template_hw = self.templates[class_name].shape
                
                nms_boxes, nms_scores = self.non_max_suppression_advanced(class_boxes, class_scores, template_hw)
                
                for box, score in zip(nms_boxes, nms_scores):
                    x1, y1, x2, y2 = box
                    iter_results.append((class_name, x1, y1, x2, y2, score))
            
            # 合并同类别分段检测（如长螺丝被检出多段）
            if len(iter_results) > 1:
                iter_results = self._merge_colinear(iter_results)
            
            # 第二步：跨类别去重
            if self.enable_cross_class_nms and len(iter_results) > 0:
                iter_results = self.cross_class_non_max_suppression(iter_results)
            
            # 第三步：删除被完全包含的大框（保留小框，更精准）
            if len(iter_results) > 1:
                iter_results = self._remove_contained_large_boxes(iter_results)
            
            # 检查本轮结果是否与已有结果重复（IoU去重）
            if iteration > 0:
                filtered = []
                for new_res in iter_results:
                    is_dup = False
                    nx1, ny1, nx2, ny2 = new_res[1], new_res[2], new_res[3], new_res[4]
                    n_area = max(0, nx2 - nx1) * max(0, ny2 - ny1)
                    if n_area == 0:
                        continue
                    for old_res in all_nms_results:
                        ox1, oy1, ox2, oy2 = old_res[1], old_res[2], old_res[3], old_res[4]
                        ix1 = max(nx1, ox1)
                        iy1 = max(ny1, oy1)
                        ix2 = min(nx2, ox2)
                        iy2 = min(ny2, oy2)
                        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                        iou = inter / min(n_area, max(0, ox2 - ox1) * max(0, oy2 - oy1) + 1e-6)
                        if iou > 0.5:
                            is_dup = True
                            break
                    if not is_dup:
                        filtered.append(new_res)
                iter_results = filtered
                print(f"与已有结果去重后保留：{len(iter_results)} 个新检测")
            
            all_nms_results.extend(iter_results)
            
            if len(iter_results) == 0:
                print("本轮未发现新零件，停止迭代")
                break
        
        # 重新统计数量
        counts = {name: 0 for name in self.templates.keys()}
        for res in all_nms_results:
            counts[res[0]] += 1

        return all_nms_results, counts

    def get_system_font(self, size):
        """获取系统可用的中文字体"""
        system = platform.system()
        font_paths = {
            'Windows': ['simhei.ttf', 'msyh.ttc', 'simsun.ttc'],
            'Darwin': ['PingFang.ttc', 'Heiti SC.ttc', 'Arial Unicode.ttf'],
            'Linux': ['NotoSansCJK-Regular.ttc', 'WenQuanYiZenHei.ttf']
        }
        
        for font_name in font_paths.get(system, []):
            try:
                return ImageFont.truetype(font_name, size)
            except IOError:
                continue
        
        print("警告：找不到中文字体，将使用默认字体")
        return ImageFont.load_default()

    def draw_results(self, image, results, counts):
        """绘制检测结果"""
        img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        
        LABEL_FONT_SIZE = 20
        COUNT_FONT_SIZE = 36
        
        font = self.get_system_font(LABEL_FONT_SIZE)
        count_font = self.get_system_font(COUNT_FONT_SIZE)
        
        for (class_name, x1, y1, x2, y2, score) in results:
            draw.rectangle([(x1, y1), (x2, y2)], outline=(0, 255, 0), width=3)
            
            label = f"{class_name}: {score:.2f}"
            text_bbox = draw.textbbox((0, 0), label, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
            
            draw.rectangle([(x1, y1 - text_height - 10), (x1 + text_width, y1)], fill=(0, 255, 0))
            draw.text((x1, y1 - text_height - 8), label, font=font, fill=(0, 0, 0))
        
        y_offset = 10
        for class_name, count in counts.items():
            text = f"{class_name}: {count}个"
            draw.text((10, y_offset), text, font=count_font, fill=(255, 0, 0))
            y_offset += 45
        
        output = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        return output

# ------------------- 主程序 -------------------
if __name__ == "__main__":
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    print(f"✅ 脚本运行目录：{SCRIPT_DIR}")
    
    # 针对大零件和小零件的最佳参数设置
    matcher = TemplateMatcher(
        threshold=0.56,  # 首轮高阈值保证精度
        auto_extract_template=True, 
        save_extracted=True, 
        max_template_size=400,
        use_mask=False, 
        strict_extraction=False,
        debug_mode=False,
        nms_overlap_thresh=0.2,
        max_center_distance=10,  # 距离阈值仅在重叠时生效，保护相邻零件
        enable_cross_class_nms=True,
        cross_class_overlap_thresh=0.28,  # 适度跨类别去重
        cross_class_center_distance=10
    )
    
    template_paths = {
        "螺丝1": os.path.join(SCRIPT_DIR, "templates", "screw1.png"),
        "螺丝2": os.path.join(SCRIPT_DIR, "templates", "screw2.png"),
        "螺丝3": os.path.join(SCRIPT_DIR, "templates", "screw3.png"),
        "螺丝4": os.path.join(SCRIPT_DIR, "templates", "screw4.png"),
        "螺丝5": os.path.join(SCRIPT_DIR, "templates", "screw5.png"),
        "螺母1": os.path.join(SCRIPT_DIR, "templates", "nut1.png"),
        "螺母2": os.path.join(SCRIPT_DIR, "templates", "nut2.png"),
        "垫片1": os.path.join(SCRIPT_DIR, "templates", "washer1.png"),
        "垫片2": os.path.join(SCRIPT_DIR, "templates", "washer2.png")
    }
    
    missing_templates = []
    for name, path in template_paths.items():
        if not os.path.exists(path):
            missing_templates.append(path)
    
    if missing_templates:
        print("\n❌ 错误：以下模板文件不存在：")
        for f in missing_templates:
            print(f"  - {f}")
        exit(1)
    
    matcher.load_templates(template_paths)
    
    test_image_path = os.path.join(SCRIPT_DIR, "test_image.png")
    if not os.path.exists(test_image_path):
        print(f"\n❌ 错误：测试图像不存在：{test_image_path}")
        exit(1)
    
    test_image = cv2.imdecode(np.fromfile(test_image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if test_image is None:
        raise ValueError(f"无法加载测试图像：{test_image_path}")
    
    print("\n🔍 正在执行检测...")
    t0 = time.time()
    results, counts = matcher.detect(test_image)
    elapsed = time.time() - t0
    print(f"\n⏱️ 检测耗时：{elapsed:.2f} 秒")
    
    print("\n📊 最终检测结果：")
    for res in results:
        print(f"类别：{res[0]}, 位置：({res[1]},{res[2]})-({res[3]},{res[4]}), 相似度：{res[5]:.2f}")
    
    print("\n📈 最终数量统计：")
    total = 0
    for name, cnt in counts.items():
        print(f"{name}: {cnt}个")
        total += cnt
    print(f"总计：{total}个零件")
    
    # 绘制结果
    output_image = matcher.draw_results(test_image, results, counts)
    
    # 保持原始比例，宽度固定为1000像素
    target_width = 689
    height, width = output_image.shape[:2]
    scale = target_width / width
    target_height = int(height * scale)
    output_image = cv2.resize(output_image, (target_width, target_height), interpolation=cv2.INTER_AREA)
    
    # 保存结果
    output_path = os.path.join(SCRIPT_DIR, "检测结果.jpg")
    cv2.imencode('.jpg', output_image)[1].tofile(output_path)
    print(f"\n💾 检测结果已保存到：{output_path}，尺寸：{target_width}x{target_height}")
    
    # 显示图像
    cv2.namedWindow("生产线零件检测结果", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("生产线零件检测结果", target_width, target_height)
    cv2.imshow("生产线零件检测结果", output_image)
    print("\n按任意键关闭窗口...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
