# 高斯模糊+边缘检测+形态学膨胀+密集度阈值

import cv2
import numpy as np


def detect_shutter_state(image_path, output_path):
    # 读取图像并转为灰度图
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 保存灰度图
    cv2.imwrite(f'{output_path}/gray_image.jpg', gray)

    # 应用高斯模糊去噪
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 保存高斯模糊后的图像
    cv2.imwrite(f'{output_path}/blurred_image.jpg', blurred)

    # 使用 Canny 边缘检测
    edges = cv2.Canny(blurred, 50, 200)

    # 保存 Canny 边缘检测结果
    cv2.imwrite(f'{output_path}/edges_image.jpg', edges)

    # 使用形态学操作（膨胀）突出边缘
    kernel = np.ones((5, 5), np.uint8)
    edges_dilated = cv2.dilate(edges, kernel, iterations=1)

    # 保存形态学处理后的图像
    cv2.imwrite(f'{output_path}/edges_dilated_image.jpg', edges_dilated)

    # 计算图像中边缘密集区域的百分比
    edge_pixels = np.sum(edges_dilated > 0)
    total_pixels = edges_dilated.size
    edge_density = edge_pixels / total_pixels

    # 根据边缘密集度判断卷帘门状态
    if edge_density > 0.15:  # 边缘密集度阈值
        return "门关闭"
    else:
        return "门开启"


if __name__ == "__main__":
    image_path = "images/20240927112919.jpg"  # 输入卷帘门图像
    output_path = "result"  # 输出中间结果的文件夹

    # 进行卷帘门状态检测并保存中间结果
    state = detect_shutter_state(image_path, output_path)
    print(f"卷帘门状态: {state}")
