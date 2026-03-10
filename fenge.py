# 普通阈值分割

import cv2
import numpy as np


def threshold_segmentation(input_image_path, output_path):
    # 读取图像并转换为灰度图像
    image = cv2.imread(input_image_path, cv2.IMREAD_GRAYSCALE)

    # 阈值分割
    _, thresholded_img = cv2.threshold(image, 90, 255, cv2.THRESH_BINARY)
    # _, thresholded_img = cv2.threshold(thresholded_img, 127, 255, cv2.THRESH_BINARY_INV)

    # 保存阈值分割结果
    cv2.imwrite(f'{output_path}/thresholded_image.jpg', thresholded_img)

    return thresholded_img




if __name__ == "__main__":
    input_image_path = "images/1_17.jpg"
    output_path = 'result'

    # 先进行阈值分割
    thresholded_img = threshold_segmentation(input_image_path, output_path)

