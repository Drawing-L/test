# otsu阈值分割

import cv2
import numpy as np
import os


def otsu_threshold(src):
    Grayscale = 256
    graynum = np.zeros(Grayscale)
    r, c = src.shape
    srcpixnum = 0

    # 统计灰度直方图并跳过背景（假设背景为黑色，即0）
    for i in range(r):
        for j in range(c):
            if src[i, j] == 0:  # 跳过黑色背景像素
                continue
            graynum[src[i, j]] += 1
            srcpixnum += 1

    # 计算每个灰度级出现的概率
    P = graynum / srcpixnum
    PK = np.zeros(Grayscale)
    MK = np.zeros(Grayscale)

    sumtmpPK = 0
    sumtmpMK = 0
    for i in range(Grayscale):
        PK[i] = sumtmpPK + P[i]  # 概率累加和
        sumtmpPK = PK[i]
        MK[i] = sumtmpMK + i * P[i]  # 灰度级累加均值
        sumtmpMK = MK[i]

    # 类间方差最大化，找到最佳阈值
    thresh = 0
    max_variance = 0
    for k in range(Grayscale):
        if PK[k] == 0 or PK[k] == 1:
            continue
        variance = (MK[Grayscale - 1] * PK[k] - MK[k]) ** 2 / (PK[k] * (1 - PK[k]))
        if variance > max_variance:
            max_variance = variance
            thresh = k

    # 根据计算出的阈值进行二值化处理
    dst = np.zeros_like(src)  # 初始化输出图像为全黑
    for i in range(r):
        for j in range(c):
            if src[i, j] == 0:  # 保持黑色背景不变
                dst[i, j] = 0
            elif src[i, j] > thresh:  # 裂缝部分大于阈值，设为白色
                dst[i, j] = 0
            else:  # 裂缝部分小于阈值，保持黑色
                dst[i, j] = 255

    return thresh, dst


if __name__ == "__main__":
    # 读取图像
    img_path = "images/1_17.jpg"  # 指定图像路径
    src = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    # 调用Otsu阈值处理函数
    thresh, dst = otsu_threshold(src)

    # 显示结果
    # print(f"Otsu 阈值: {thresh}")
    # cv2.imshow("Original Image", src)
    # cv2.imshow("Otsu Thresholded Image", dst)

    # 指定存储路径
    save_dir = "result"  # 指定保存的目录
    os.makedirs(save_dir, exist_ok=True)  # 创建目录（如果不存在的话）

    # 保存二值化后的图像
    save_path = os.path.join(save_dir, "otsu_thresholded_image.jpg")
    cv2.imwrite(save_path, dst)
    print(f"二值化图像已保存至: {save_path}")

    # 按任意键关闭窗口
    cv2.waitKey(0)
    cv2.destroyAllWindows()
