import cv2
import numpy as np
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from .template import extract_part_from_template, auto_resize_template, rotate_image
from .preprocess import preprocess
from .postprocess import (
    non_max_suppression_advanced,
    merge_colinear,
    cross_class_non_max_suppression,
    remove_contained_large_boxes,
)
from .visualize import draw_results


class TemplateMatcher:
    def __init__(self, threshold=0.62, method=cv2.TM_CCOEFF_NORMED,
                 auto_extract_template=True, save_extracted=True,
                 max_template_size=400,
                 use_mask=False,
                 strict_extraction=False, debug_mode=False,
                 nms_overlap_thresh=0.30,
                 max_center_distance=8,
                 enable_cross_class_nms=True,
                 cross_class_overlap_thresh=0.35,
                 cross_class_center_distance=5,
                 use_pyramid=True,
                 pyramid_scales=None,
                 coarse_angle_step=45,
                 medium_angle_step=10,
                 fine_angle_step=6,
                 angle_refine_range=12,
                 roi_padding_ratio=0.4,
                 max_coarse_peaks_per_angle=10):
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
        self.use_pyramid = use_pyramid
        self.pyramid_scales = pyramid_scales or [0.25, 0.5, 1.0]
        self.coarse_angle_step = coarse_angle_step
        self.medium_angle_step = medium_angle_step
        self.fine_angle_step = fine_angle_step
        self.angle_refine_range = angle_refine_range
        self.roi_padding_ratio = roi_padding_ratio
        self.max_coarse_peaks_per_angle = max_coarse_peaks_per_angle
        self.templates = {}
        self.template_masks = {}
        self._rotated_cache = {}

    def load_templates(self, template_paths):
        for name, path in template_paths.items():
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"无法加载模板：{path}")

            print(f"\n📄 正在处理模板：{name}，原始尺寸：{img.shape}")

            if self.auto_extract_template:
                save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extracted_templates")
                img = extract_part_from_template(img, name, max_template_size=self.max_template_size,
                                                  save_extracted=self.save_extracted,
                                                  save_dir=save_dir,
                                                  debug_mode=self.debug_mode)
            else:
                img = auto_resize_template(img, self.max_template_size)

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
        return preprocess(image)

    def rotate_image(self, image, angle, border_value=255):
        return rotate_image(image, angle, border_value)

    def non_max_suppression_advanced(self, boxes, scores, template_hw=None):
        return non_max_suppression_advanced(boxes, scores, template_hw, self.nms_overlap_thresh)

    def _merge_colinear(self, results):
        return merge_colinear(results)

    def cross_class_non_max_suppression(self, all_results):
        if not self.enable_cross_class_nms or len(all_results) == 0:
            return all_results
        return cross_class_non_max_suppression(all_results, self.cross_class_overlap_thresh,
                                                self.cross_class_center_distance)

    def _remove_contained_large_boxes(self, results):
        return remove_contained_large_boxes(results)

    def draw_results(self, image, results, counts):
        return draw_results(image, results, counts)

    def _find_peaks(self, response, threshold, min_distance=5, kernel=None, max_peaks=None):
        response = response.astype(np.float32)
        if kernel is None:
            kernel_size = 2 * min_distance + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        dilated = cv2.dilate(response, kernel)
        peak_mask = (response == dilated) & (response >= threshold)
        ys, xs = np.where(peak_mask)
        scores = response[ys, xs]
        if max_peaks is not None and len(scores) > max_peaks:
            top_indices = np.argsort(scores)[-max_peaks:]
            xs = xs[top_indices]
            ys = ys[top_indices]
            scores = scores[top_indices]
        return list(zip(xs, ys, scores))

    def _single_pass_detect(self, image, scales, angles, threshold_override=None, rotated_cache=None,
                             track_angles=False, max_peaks=None):
        effective_threshold = threshold_override if threshold_override is not None else self.threshold
        processed = self.preprocess(image)
        img_h, img_w = processed.shape
        all_boxes = []
        all_scores = []
        all_classes = []
        all_angles_out = []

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
                                min_peak_dist, kernel, max_peaks
                            ): angle
                            for angle in angles
                        }
                        for future in as_completed(future_to_angle):
                            b, s, c, a = future.result()
                            all_boxes.extend(b)
                            all_scores.extend(s)
                            all_classes.extend(c)
                            if track_angles:
                                all_angles_out.extend(a)
                else:
                    for angle in angles:
                        b, s, c, a = self._process_one_angle(
                            scaled_img, class_name, template, mask,
                            angle, effective_threshold, scale,
                            class_cache if has_cache else None,
                            min_peak_dist, kernel, max_peaks
                        )
                        all_boxes.extend(b)
                        all_scores.extend(s)
                        all_classes.extend(c)
                        if track_angles:
                            all_angles_out.extend(a)

        if track_angles:
            return all_boxes, all_scores, all_classes, all_angles_out
        return all_boxes, all_scores, all_classes

    def _process_one_angle(self, scaled_img, class_name, template, mask,
                           angle, effective_threshold, scale,
                           class_cache, min_peak_dist, kernel, max_peaks=None):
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
            return [], [], [], []

        if self.use_mask and rotated_mask is not None:
            try:
                res = cv2.matchTemplate(scaled_img, rotated_template, self.method, mask=rotated_mask)
            except cv2.error:
                res = cv2.matchTemplate(scaled_img, rotated_template, self.method)
        else:
            res = cv2.matchTemplate(scaled_img, rotated_template, self.method)

        res = np.nan_to_num(res, nan=0.0, posinf=1.0, neginf=0.0)
        peaks = self._find_peaks(res, effective_threshold, min_peak_dist, kernel, max_peaks)

        tw, th = rotated_template.shape[1], rotated_template.shape[0]
        local_boxes = []
        local_scores = []
        local_classes = []

        for x, y, score in peaks:
            local_boxes.append([int(x / scale), int(y / scale),
                                int((x + tw) / scale), int((y + th) / scale)])
            local_scores.append(score)
            local_classes.append(class_name)

        return local_boxes, local_scores, local_classes, [angle] * len(local_boxes)

    def _pyramid_angle_nms(self, detections_with_angles, overlap_thresh, center_dist):
        if len(detections_with_angles) <= 1:
            return detections_with_angles
        dets = sorted(detections_with_angles, key=lambda d: d[5], reverse=True)
        keep = []
        for det in dets:
            cls_i, x1, y1, x2, y2, score, angle = det
            keep_it = True
            for k in keep:
                cls_k, kx1, ky1, kx2, ky2, _, _ = k
                if cls_i != cls_k:
                    continue
                ox1, oy1 = max(x1, kx1), max(y1, ky1)
                ox2, oy2 = min(x2, kx2), min(y2, ky2)
                ow = max(0, ox2 - ox1)
                oh = max(0, oy2 - oy1)
                inter = ow * oh
                area_i = max(1, (x2 - x1) * (y2 - y1))
                area_k = max(1, (kx2 - kx1) * (ky2 - ky1))
                iou = inter / max(area_i, area_k)
                cx_i = (x1 + x2) / 2
                cy_i = (y1 + y2) / 2
                cx_k = (kx1 + kx2) / 2
                cy_k = (ky1 + ky2) / 2
                dist = np.sqrt((cx_i - cx_k)**2 + (cy_i - cy_k)**2)
                if iou > overlap_thresh or dist < center_dist:
                    keep_it = False
                    break
            if keep_it:
                keep.append(det)
        return keep

    def _pyramid_coarse_detect(self, image, scale, angles, threshold):
        img_h, img_w = image.shape[:2]
        scaled_w, scaled_h = max(1, int(img_w * scale)), max(1, int(img_h * scale))
        small_img = cv2.resize(image, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)

        orig_templates, orig_masks = self.templates, self.template_masks
        coarse_templates, coarse_masks = {}, {}
        for cls, tpl in orig_templates.items():
            th, tw = tpl.shape[:2]
            new_w, new_h = max(1, int(tw * scale)), max(1, int(th * scale))
            coarse_templates[cls] = cv2.resize(tpl, (new_w, new_h), interpolation=cv2.INTER_AREA)
            coarse_masks[cls] = cv2.resize(orig_masks[cls], (new_w, new_h), interpolation=cv2.NEAREST) \
                if orig_masks.get(cls) is not None else None

        self.templates, self.template_masks = coarse_templates, coarse_masks
        orig_cache, self._rotated_cache = self._rotated_cache, {}

        t_cd = time.time()
        boxes, scores, classes, angles_out = self._single_pass_detect(
            small_img, [1.0], angles, threshold_override=threshold, track_angles=True,
            max_peaks=self.max_coarse_peaks_per_angle)
        print(f"   ⏱ 粗搜索匹配耗时：{time.time() - t_cd:.2f}s")

        self.templates, self.template_masks, self._rotated_cache = orig_templates, orig_masks, orig_cache

        results = []
        for i in range(len(boxes)):
            results.append((classes[i],
                            int(boxes[i][0] / scale), int(boxes[i][1] / scale),
                            int(boxes[i][2] / scale), int(boxes[i][3] / scale),
                            float(scores[i]), float(angles_out[i])))
        return results

    def _pyramid_refine_candidates(self, image, candidates, level_angle_step, base_threshold):
        if not candidates:
            return []
        t_total = time.time()
        processed = self.preprocess(image)
        print(f"   ⏱ 精化-预处理耗时：{time.time() - t_total:.2f}s")
        img_h, img_w = processed.shape[:2]
        refined_all = []

        class_cands = {}
        for cand in candidates:
            class_cands.setdefault(cand[0], []).append(cand)

        for cls, cands_list in class_cands.items():
            template = self.templates[cls]
            th, tw = template.shape[:2]
            pad_x = int(max(tw, th) * self.roi_padding_ratio)
            pad_y = int(max(tw, th) * self.roi_padding_ratio)

            rot_cache = {}

            for cand in cands_list:
                _, x1, y1, x2, y2, score, coarse_angle = cand
                rx1 = max(0, x1 - pad_x)
                ry1 = max(0, y1 - pad_y)
                rx2 = min(img_w, x2 + pad_x)
                ry2 = min(img_h, y2 + pad_y)

                roi = processed[ry1:ry2, rx1:rx2]
                if roi.shape[0] < th or roi.shape[1] < tw:
                    continue

                refine_angles = sorted(list(set(
                    round(float(a % 360), 1) for a in np.arange(
                        coarse_angle - self.angle_refine_range,
                        coarse_angle + self.angle_refine_range + 0.1,
                        level_angle_step))))

                for angle in refine_angles:
                    if angle in rot_cache:
                        rot_tpl, rot_mask = rot_cache[angle]
                    else:
                        rot_tpl, _ = self.rotate_image(template, angle)
                        rot_mask = self.rotate_image(self.template_masks[cls], angle, border_value=0)[0] \
                            if self.use_mask and self.template_masks.get(cls) is not None else None
                        rot_cache[angle] = (rot_tpl, rot_mask)

                    if rot_tpl.shape[0] > roi.shape[0] or rot_tpl.shape[1] > roi.shape[1]:
                        continue

                    try:
                        res = cv2.matchTemplate(roi, rot_tpl, self.method, mask=rot_mask) \
                            if rot_mask is not None else cv2.matchTemplate(roi, rot_tpl, self.method)
                    except cv2.error:
                        res = cv2.matchTemplate(roi, rot_tpl, self.method)

                    res = np.nan_to_num(res, nan=0.0)
                    min_dist = max(3, min(th, tw) // 8)
                    for x, y, sc in self._find_peaks(res, base_threshold, min_dist):
                        refined_all.append((
                            cls, rx1 + x, ry1 + y,
                            rx1 + x + rot_tpl.shape[1], ry1 + y + rot_tpl.shape[0],
                            float(sc)))

        screw_classes = ["螺丝1", "螺丝2", "螺丝3", "螺丝4", "螺丝5"]
        for cls, cands_list in class_cands.items():
            if cls not in screw_classes:
                continue
            neighbors = [sc for sc in screw_classes if sc != cls]

            for ncls in neighbors:
                nbr_tpl = self.templates[ncls]
                nbr_th, nbr_tw = nbr_tpl.shape[:2]
                nbr_px = int(max(nbr_tw, nbr_th) * self.roi_padding_ratio)
                nbr_py = int(max(nbr_tw, nbr_th) * self.roi_padding_ratio)

                rot_cache_nbr = {}
                for cand in cands_list:
                    _, x1, y1, x2, y2, score, coarse_angle = cand
                    rx1 = max(0, x1 - nbr_px)
                    ry1 = max(0, y1 - nbr_py)
                    rx2 = min(img_w, x2 + nbr_px)
                    ry2 = min(img_h, y2 + nbr_py)

                    roi = processed[ry1:ry2, rx1:rx2]
                    if roi.shape[0] < nbr_th or roi.shape[1] < nbr_tw:
                        continue

                    refine_angles = sorted(list(set(
                        round(float(a % 360), 1) for a in np.arange(
                            coarse_angle - self.angle_refine_range,
                            coarse_angle + self.angle_refine_range + 0.1,
                            level_angle_step))))

                    for angle in refine_angles:
                        if angle in rot_cache_nbr:
                            rot_tpl, rot_mask = rot_cache_nbr[angle]
                        else:
                            rot_tpl, _ = self.rotate_image(nbr_tpl, angle)
                            rot_mask = self.rotate_image(self.template_masks[ncls], angle, border_value=0)[0] \
                                if self.use_mask and self.template_masks.get(ncls) is not None else None
                            rot_cache_nbr[angle] = (rot_tpl, rot_mask)

                        if rot_tpl.shape[0] > roi.shape[0] or rot_tpl.shape[1] > roi.shape[1]:
                            continue

                        try:
                            res = cv2.matchTemplate(roi, rot_tpl, self.method, mask=rot_mask) \
                                if rot_mask is not None else cv2.matchTemplate(roi, rot_tpl, self.method)
                        except cv2.error:
                            res = cv2.matchTemplate(roi, rot_tpl, self.method)

                        res = np.nan_to_num(res, nan=0.0)
                        min_dist = max(3, min(nbr_th, nbr_tw) // 8)
                        for x, y, sc in self._find_peaks(res, base_threshold, min_dist):
                            refined_all.append((
                                ncls, rx1 + x, ry1 + y,
                                rx1 + x + rot_tpl.shape[1], ry1 + y + rot_tpl.shape[0],
                                float(sc)))

        print(f"   ⏱ 精化总耗时：{time.time() - t_total:.2f}s ({len(candidates)}候选→{len(refined_all)}检出)")
        return refined_all

    def _detect_pyramid_pass(self, image, scales, angles, current_threshold):
        if not self.use_pyramid:
            print("   ❌ 金字塔模式已关闭，不应进入此函数。")
            return []
        print("   🔺 启动金字塔加速搜寻")
        coarse_angles = list(np.arange(0, 360, self.coarse_angle_step))
        coarse_thresh = max(0.55, current_threshold - 0.06)

        coarse_dets = self._pyramid_coarse_detect(image, self.pyramid_scales[0], coarse_angles, coarse_thresh)
        if not coarse_dets:
            return []

        nms_keep = self._pyramid_angle_nms(coarse_dets, self.nms_overlap_thresh + 0.1,
                                             self.max_center_distance + 3)
        fine_dets = self._pyramid_refine_candidates(image, nms_keep, self.fine_angle_step, current_threshold)

        if not fine_dets:
            fine_dets = [(d[0], int(d[1]), int(d[2]), int(d[3]), int(d[4]), float(d[5])) for d in nms_keep]

        final_results = []
        for cls in set([r[0] for r in fine_dets]):
            items = [r for r in fine_dets if r[0] == cls]
            nms_b, nms_s = self.non_max_suppression_advanced(
                [[r[1], r[2], r[3], r[4]] for r in items],
                [r[5] for r in items],
                self.templates[cls].shape)
            for b, s in zip(nms_b, nms_s):
                final_results.append((cls, b[0], b[1], b[2], b[3], s))
        return final_results

    def detect(self, image,
               scales=[1.0],
               angles=[0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180,
                       190, 200, 210, 220, 230, 240, 250, 260, 270, 280, 290, 300, 310, 320, 330, 340, 350],
               max_iterations=2):
        cv2.setNumThreads(1)
        all_nms_results = []

        rotated_cache = {}
        if not self.use_pyramid:
            print("   🔄 已切换到全图暴力匹配模式，预计算旋转模板...")
            for cls, template in self.templates.items():
                rotated_cache[cls] = {
                    a: (self.rotate_image(template, a)[0],
                        self.rotate_image(self.template_masks[cls], a, border_value=0)[0]
                        if self.template_masks.get(cls) is not None else None)
                    for a in angles
                }

        if self.debug_mode:
            cv2.imshow("预处理后的测试图像", cv2.resize(self.preprocess(image), (800, 600)))
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        for iteration in range(max_iterations):
            current_threshold = self.threshold if iteration == 0 else max(0.55, self.threshold - 0.08)

            if iteration == 0:
                work_img = image
            else:
                work_img = image.copy()
                mask_layer = np.ones(image.shape[:2], dtype=np.uint8) * 255
                for res in all_nms_results:
                    x1, y1, x2, y2 = res[1], res[2], res[3], res[4]
                    margin = 2
                    mx1 = max(0, x1 + margin)
                    my1 = max(0, y1 + margin)
                    mx2 = min(mask_layer.shape[1], x2 - margin)
                    my2 = min(mask_layer.shape[0], y2 - margin)
                    if mx2 > mx1 and my2 > my1:
                        mask_layer[my1:my2, mx1:mx2] = 0

                if len(image.shape) == 3:
                    for c in range(3):
                        work_img[:, :, c] = np.where(mask_layer == 0, 200, work_img[:, :, c])
                else:
                    work_img = np.where(mask_layer == 0, 200, work_img).astype(np.uint8)

            print(f"\n{'='*40}")
            print(f"第 {iteration+1} 轮检测（阈值={current_threshold:.2f}）...")
            print(f"{'='*40}")

            if self.use_pyramid:
                print("   🔺 正在执行金字塔加速搜寻...")
                iter_results = self._detect_pyramid_pass(work_img, scales, angles, current_threshold)
            else:
                print("   🔄 正在执行全图暴力匹配...")
                all_boxes, all_scores, all_classes = self._single_pass_detect(
                    work_img, scales, angles, current_threshold, rotated_cache)
                iter_results = []
                for cls in set(all_classes):
                    idx = [i for i, c in enumerate(all_classes) if c == cls]
                    nms_b, nms_s = self.non_max_suppression_advanced(
                        [all_boxes[i] for i in idx],
                        [all_scores[i] for i in idx],
                        self.templates[cls].shape)
                    for b, s in zip(nms_b, nms_s):
                        iter_results.append((cls, b[0], b[1], b[2], b[3], s))

            if len(iter_results) > 1:
                iter_results = self._merge_colinear(iter_results)
            if self.enable_cross_class_nms and len(iter_results) > 0:
                iter_results = self.cross_class_non_max_suppression(iter_results)
            if len(iter_results) > 1:
                iter_results = self._remove_contained_large_boxes(iter_results)

            if iteration > 0:
                filtered = []
                for new_res in iter_results:
                    nx1, ny1, nx2, ny2 = new_res[1:5]
                    n_area = max(0, nx2 - nx1) * max(0, ny2 - ny1)
                    if n_area == 0:
                        continue
                    is_dup = any(
                        max(0, min(nx2, old[3]) - max(nx1, old[1])) *
                        max(0, min(ny2, old[4]) - max(ny1, old[2])) /
                        min(n_area, max(0, old[3]-old[1])*max(0, old[4]-old[2]) + 1e-6) > 0.5
                        for old in all_nms_results)
                    if not is_dup:
                        filtered.append(new_res)
                iter_results = filtered

            all_nms_results.extend(iter_results)
            if len(iter_results) == 0:
                break

        counts = {name: sum(1 for r in all_nms_results if r[0] == name) for name in self.templates}
        return all_nms_results, counts
