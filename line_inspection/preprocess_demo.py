"""
预处理工具：待检测图片 → 全白底、去阴影
用法：python preprocess_demo.py <输入图片> [输出路径]
"""
import cv2
import numpy as np
import sys
import os


def preprocess_to_white_bg(image, bg_kernel_ratio=0.08):
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 1. 暗底 → 反转
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if float(np.mean(border)) < 128:
        gray = 255 - gray

    # 2. 大核闭运算提取背景（填补暗零件，保留纯背景）
    ksize = max(31, int(min(h, w) * bg_kernel_ratio)) // 2 * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)

    # 3. 除法校正：pixel / bg * 255。背景→255，暗零件→保持暗
    bg_f = bg.astype(np.float32)
    bg_f[bg_f < 1] = 1  # 防除零
    result = (gray.astype(np.float32) / bg_f * 255).clip(0, 255).astype(np.uint8)

    return cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)


def main():
    if len(sys.argv) < 2:
        print("用法: python preprocess_demo.py <输入图片> [输出路径]")
        print("示例: python preprocess_demo.py test.jpg test_white.jpg")
        sys.exit(1)

    input_path = sys.argv[1]
    if not os.path.exists(input_path):
        print(f"❌ 文件不存在: {input_path}")
        sys.exit(1)

    output_path = sys.argv[2] if len(sys.argv) >= 3 else os.path.splitext(input_path)[0] + "_white" + os.path.splitext(input_path)[1]

    print(f"📷 读取: {input_path}")
    image = cv2.imdecode(np.fromfile(input_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        print("❌ 无法读取")
        sys.exit(1)

    print(f"   尺寸: {image.shape[1]}x{image.shape[0]}")
    print("🔧 处理中...")
    result = preprocess_to_white_bg(image)

    cv2.imencode(os.path.splitext(output_path)[1], result)[1].tofile(output_path)
    print(f"💾 已保存: {output_path}")

    # 对比显示
    h, w = image.shape[:2]
    s = min(800 / w, 600 / h, 1.0)
    dh, dw = int(h * s), int(w * s)
    side = np.hstack([cv2.resize(image, (dw, dh)), cv2.resize(result, (dw, dh))])
    cv2.putText(side, "Before", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(side, "After", (dw + 10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.namedWindow("Before / After", cv2.WINDOW_NORMAL)
    cv2.imshow("Before / After", side)
    print("\n按任意键关闭...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
