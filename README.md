# 生产线零件检测系统

基于 OpenCV 模板匹配的多类别、多角度零件检测系统，支持螺丝、螺母、垫片的自动识别与计数。

## 项目结构

```
line_inspection/
├── line_inspection/           # 核心 Python 包
│   ├── __init__.py            # 包入口，导出 TemplateMatcher
│   ├── preprocess.py          # 图像预处理（CLAHE、边缘增强、归一化）
│   ├── template.py            # 模板提取、裁剪缩放、旋转
│   ├── matcher.py             # 核心匹配逻辑（金字塔加速 / 暴力匹配）
│   ├── postprocess.py         # 后处理（NMS、共线合并、跨类去重）
│   └── visualize.py           # 结果可视化（中文标签绘制）
├── templates/                 # 原始模板图片（未提取）
├── extracted_templates/       # 自动提取裁剪后的模板
├── main.py                    # 生产检测主入口
├── preprocess_demo.py         # 图片背景白化预处理工具
├── inspection.py              # 旧版单文件实现（历史遗留）
├── 使用说明.txt                # 中文使用说明
└── test_image*.png            # 测试图片
```

## 快速开始

### 环境要求

- Python 3.8+
- opencv-python
- numpy
- Pillow

```bash
pip install opencv-python numpy Pillow
```

### 使用流程

**1. 图片预处理**（将检测图片背景转为纯白色，大幅提升准确率）

```bash
python preprocess_demo.py <输入图片> [输出图片命名]
```

示例：

```bash
python preprocess_demo.py test_image7.png test_image.png
```

**2. 执行检测**

```bash
python main.py
```

检测结果会按时间保存为 `检测结果_YYYYMMDD_HHMMSS.jpg`，并弹窗显示。

## 模块说明

| 模块 | 功能 |
|---|---|
| `preprocess.py` | CLAHE 自适应直方图均衡 + GaussianBlur + Canny 边缘增强 + 归一化 |
| `template.py` | OTSU 自适应二值化提取前景、轮廓检测自动裁剪、自适应缩放、任意角度旋转 |
| `matcher.py` | `TemplateMatcher` 核心类；支持金字塔粗-精搜索和全图暴力匹配两种模式 |
| `postprocess.py` | 非极大值抑制（NMS）、共线检测框合并、跨类别重叠去重、内含大框移除 |
| `visualize.py` | 用 Pillow 绘制检测框 + 中文标签 + 数量统计，支持多系统字体回退 |

## 检测流程

```
输入图片 → 预处理（CLAHE + 边缘增强）
         → 多尺度 / 多角度模板匹配
         → 非极大值抑制（NMS）
         → 共线框合并
         → 跨类别去重
         → 内含大框移除
         → 数量统计
         → 结果可视化（标注 + 保存）
```

## 核心参数说明

| 参数 | 默认值 | 说明 |
|---|---|---|
| `threshold` | `0.62` | 匹配相似度阈值，越高越严格 |
| `use_pyramid` | `True` | `True` 启用金字塔加速（快，略低准确率）；`False` 为全图暴力全角匹配（慢，更准） |
| `coarse_angle_step` | `20` | 粗搜索角度步长（°） |
| `fine_angle_step` | `6` | 精搜索角度步长（°） |
| `angle_refine_range` | `12` | 精搜索角度范围（±°） |
| `nms_overlap_thresh` | `0.30` | NMS 重叠阈值 |
| `enable_cross_class_nms` | `True` | 是否启用跨类别去重 |
| `max_iterations` | `2` | 最多检测轮数（第二轮用更低阈值检测遗漏零件） |

在 `main.py` 中修改 `use_pyramid=False` 可切换到高精度慢速模式。

## 检测类别

| 类别 | 模板数量 | 说明 |
|---|---|---|
| 螺丝 | 5 种（螺丝1~螺丝5） | 不同规格的螺钉/螺栓 |
| 螺母 | 2 种（螺母1~螺母2） | 不同规格的六角/圆形螺母 |
| 垫片 | 2 种（垫片1~垫片2） | 不同规格的平垫圈 |

## 许可

使用说明：
1. 导入需要检测的图片（零件模板保存在extracted_templates中）
2. 运行preprocess_demo.py，使用命令‘python preprocess_demo.py <输入图片> [输出图片命名]’
（例如python preprocess_demo.py test_image7.png test_image.png ）转换图片背景，将背景处理为纯白色能大幅提升检测准确率
3. 将处理后图片重命名为test_image.png待检测
4. 运行main.py（也可将main.py中主函数里面的use_pyramid=True改为False调用另一组函数——准确率更高但速度较慢）进行零件检测，
检测结果会按时间保存于当前文件夹中



本项目仅供学习参考。
