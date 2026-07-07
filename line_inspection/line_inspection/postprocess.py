import numpy as np


def non_max_suppression_advanced(boxes, scores, template_hw=None, nms_overlap_thresh=0.30):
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

        to_delete = np.where((overlap > nms_overlap_thresh) |
                            (distance < adaptive_dist))[0]

        idxs = np.delete(idxs, np.concatenate(([last], to_delete)))

    return boxes[pick].astype("int"), [scores[i] for i in pick]


def merge_colinear(results):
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
            if y_ov_r > 0.6 and (x_ov > 0 or x_gap <= GAP_TOLERANCE):
                should_merge = True
            elif x_ov_r > 0.6 and (y_ov > 0 or y_gap <= GAP_TOLERANCE):
                should_merge = True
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


def cross_class_non_max_suppression(all_results, cross_class_overlap_thresh=0.35,
                                     cross_class_center_distance=5):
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

        to_delete = np.where((iou > cross_class_overlap_thresh) |
                            (center_dist < cross_class_center_distance))[0]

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


def remove_contained_large_boxes(results):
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
                if area_j >= area_i * 1.5:
                    to_remove.add(j)
            elif j_in_i and not i_in_j:
                if area_i >= area_j * 1.5:
                    to_remove.add(i)
            elif i_in_j and j_in_i:
                if score_i >= score_j:
                    to_remove.add(j)
                else:
                    to_remove.add(i)

    if to_remove:
        print(f"   🗑️ 移除完全包含的大框：{len(to_remove)} 个")

    return [r for i, r in enumerate(results) if i not in to_remove]
