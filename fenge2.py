# 阈值分割+去噪+KD树

import cv2
import numpy as np


def threshold_segmentation(input_image_path, output_path):
    # 读取图像并转换为灰度图像
    image = cv2.imread(input_image_path, cv2.IMREAD_GRAYSCALE)

    # 阈值分割
    _, thresholded_img = cv2.threshold(image, 110, 255, cv2.THRESH_BINARY)
    _, thresholded_img = cv2.threshold(thresholded_img, 127, 255, cv2.THRESH_BINARY_INV)

    # 保存阈值分割结果
    cv2.imwrite(f'{output_path}/thresholded_image.jpg', thresholded_img)

    return thresholded_img


def denoise_image(thresholded_img, output_path):
    # 找到所有连通区域
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thresholded_img, connectivity=8)

    # 获取每个连通区域的面积
    areas = stats[1:, cv2.CC_STAT_AREA]

    # 找到最大的连通区域（假设为裂缝）
    max_area = max(areas)

    # 创建一个新的二值图像用于存储去噪后的图像
    denoised_img = np.zeros(labels.shape, dtype=np.uint8)

    # 保留面积大于某个比例阈值的连通区域
    for i in range(1, num_labels):
        if areas[i - 1] >= 0.1 * max_area:  # 比如，设定为最大面积的10%
            denoised_img[labels == i] = 255

    # 保存去噪后的图像
    cv2.imwrite(f'{output_path}/denoised_image.jpg', denoised_img)

    return denoised_img


def connect_endpoints(denoised_img, output_path, threshold=20):
    # 查找骨架线的端点
    skeleton = cv2.ximgproc.thinning(denoised_img, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
    endpoints = []

    # 定义一个函数来查找骨架的端点
    def is_endpoint(x, y):
        neighbors = np.sum(skeleton[y - 1:y + 2, x - 1:x + 2] > 0) - 1
        return neighbors == 1

    for y in range(1, skeleton.shape[0] - 1):
        for x in range(1, skeleton.shape[1] - 1):
            if skeleton[y, x] > 0 and is_endpoint(x, y):
                endpoints.append((x, y))

    # 使用KD树连接端点
    from scipy.spatial import KDTree
    tree = KDTree(endpoints)
    connections = []
    for i, point in enumerate(endpoints):
        distances, indices = tree.query(point, k=len(endpoints))
        for j, dist in zip(indices, distances):
            if i != j and dist < threshold:
                connections.append((point, endpoints[j]))

    # 绘制连接线
    connected_img = cv2.cvtColor(denoised_img, cv2.COLOR_GRAY2BGR)
    for (x1, y1), (x2, y2) in connections:
        cv2.line(connected_img, (x1, y1), (x2, y2), (0, 255, 0), 1)

    # 保存连接端点的图像
    cv2.imwrite(f'{output_path}/connected_endpoints.jpg', connected_img)

    # 变换绿色像素点为白色
    mask = (connected_img[:, :, 0] == 0) & (connected_img[:, :, 1] == 255) & (connected_img[:, :, 2] == 0)
    connected_img[mask] = [255, 255, 255]
    cv2.imwrite(f'{output_path}/connected_endpoints_transformed.jpg', connected_img)

    return connected_img


if __name__ == "__main__":
    input_image_path = "images/20240927113105.jpg"
    output_path = 'result'

    # 先进行阈值分割
    thresholded_img = threshold_segmentation(input_image_path, output_path)

    # 再进行去噪
    denoised_img = denoise_image(thresholded_img, output_path)

    # 最后连接裂缝端点
    connect_endpoints(denoised_img, output_path)
