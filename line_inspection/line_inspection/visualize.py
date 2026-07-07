import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import platform


def get_system_font(size):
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


def draw_results(image, results, counts):
    LABEL_FONT_SIZE = 20
    COUNT_FONT_SIZE = 36

    img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    font = get_system_font(LABEL_FONT_SIZE)
    count_font = get_system_font(COUNT_FONT_SIZE)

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
