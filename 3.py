# otsu分割+边缘检测+直线检测

import cv2
import numpy as np
import os

def otsu_threshold(src):
    # Otsu 阈值分割
    _, dst = cv2.threshold(src, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return dst

def detect_shutter_state(image_path, output_path, angle_threshold=10):
    # 读取图像并转为灰度图
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Otsu 阈值分割预处理
    otsu_binary = otsu_threshold(gray)
    cv2.imwrite(f'{output_path}/otsu_thresholded_image.jpg', otsu_binary)

    # 应用高斯模糊去噪
    # blurred = cv2.GaussianBlur(otsu_binary, (5, 5), 0)
    # cv2.imwrite(f'{output_path}/blurred_image.jpg', blurred)

    # 使用 Canny 边缘检测
    edges = cv2.Canny(otsu_binary, 50, 150)
    cv2.imwrite(f'{output_path}/edges_image.jpg', edges)

    # 使用霍夫直线变换检测直线
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100, minLineLength=100, maxLineGap=10)

    # 绘制有效的直线
    line_image = np.copy(image)
    valid_lines = []
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]

            # 计算直线的角度
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            angle = abs(angle)  # 只关心角度的绝对值

            # 忽略角度超过阈值的直线（仅保留接近垂直或水平的直线）
            if angle <= angle_threshold or angle >= (90 - angle_threshold):
                valid_lines.append(line)
                cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # 保存带有效直线的图像
        cv2.imwrite(f'{output_path}/valid_lines_detected_image.jpg', line_image)

    # 计算有效直线的数量
    num_lines = len(valid_lines)

    # 输出有效直线的数量
    print(f"检测到的有效直线数量: {num_lines}")

    # 根据有效直线数量判断卷帘门状态
    if num_lines > 250:  # 设置阈值为10，根据情况调整
        return "门关闭"
    else:
        return "门开启"

if __name__ == "__main__":
    image_path = "images/20241015102047.jpg"  # 输入卷帘门图像路径
    output_path = "result"  # 输出中间结果的文件夹

    # 创建输出文件夹
    os.makedirs(output_path, exist_ok=True)

    # 进行卷帘门状态检测并保存中间结果，设置角度阈值为 10 度
    state = detect_shutter_state(image_path, output_path, angle_threshold=5)
    print(f"卷帘门状态: {state}")
