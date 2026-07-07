import cv2
import numpy as np
import os
from datetime import datetime
import time
from line_inspection import TemplateMatcher


def main():
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    print(f"✅ 脚本运行目录：{SCRIPT_DIR}")

    matcher = TemplateMatcher(
        threshold=0.62,
        auto_extract_template=False,
        save_extracted=False,
        max_template_size=400,
        use_mask=False,
        strict_extraction=False,
        debug_mode=False,
        nms_overlap_thresh=0.30,
        max_center_distance=8,
        enable_cross_class_nms=True,
        cross_class_overlap_thresh=0.35,
        cross_class_center_distance=5,
        pyramid_scales=[0.25,0.5,1],
        coarse_angle_step=20,
        medium_angle_step=10,
        fine_angle_step=6,
        angle_refine_range=12,
        roi_padding_ratio=0.4,
        max_coarse_peaks_per_angle=10,
        use_pyramid=True
    )

    template_paths = {
        "螺丝1": os.path.join(SCRIPT_DIR, "extracted_templates", "螺丝1_extracted.png"),
        "螺丝2": os.path.join(SCRIPT_DIR, "extracted_templates", "螺丝2_extracted.png"),
        "螺丝3": os.path.join(SCRIPT_DIR, "extracted_templates", "螺丝3_extracted.png"),
        "螺丝4": os.path.join(SCRIPT_DIR, "extracted_templates", "螺丝4_extracted.png"),
        "螺丝5": os.path.join(SCRIPT_DIR, "extracted_templates", "螺丝5_extracted.png"),
        "螺母1": os.path.join(SCRIPT_DIR, "extracted_templates", "螺母1_extracted.png"),
        "螺母2": os.path.join(SCRIPT_DIR, "extracted_templates", "螺母2_extracted.png"),
        "垫片1": os.path.join(SCRIPT_DIR, "extracted_templates", "垫片1_extracted.png"),
        "垫片2": os.path.join(SCRIPT_DIR, "extracted_templates", "垫片2_extracted.png")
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

    output_image = matcher.draw_results(test_image, results, counts)

    target_width = 689
    height, width = output_image.shape[:2]
    scale = target_width / width
    target_height = int(height * scale)
    output_image = cv2.resize(output_image, (target_width, target_height), interpolation=cv2.INTER_AREA)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(SCRIPT_DIR, f"检测结果_{timestamp}.jpg")
    cv2.imencode('.jpg', output_image)[1].tofile(output_path)
    print(f"\n💾 检测结果已保存到：{output_path}，尺寸：{target_width}x{target_height}")

    cv2.namedWindow("生产线零件检测结果", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("生产线零件检测结果", target_width, target_height)
    cv2.imshow("生产线零件检测结果", output_image)
    print("\n按任意键关闭窗口...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
