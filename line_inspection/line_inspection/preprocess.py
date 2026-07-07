import cv2
import numpy as np


def preprocess(image):
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    equalized = clahe.apply(blurred)

    edges = cv2.Canny(equalized, 50, 150)
    enhanced = cv2.addWeighted(equalized, 0.7, edges, 0.3, 0)

    normalized = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)

    return normalized
