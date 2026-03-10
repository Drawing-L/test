from flask import Flask, request, jsonify
import cv2
import numpy as np
import os
import requests

app = Flask(__name__)

def download_image(image_url, output_path):
    """下载图像到指定路径"""
    response = requests.get(image_url)
    if response.status_code == 200:
        with open(output_path, 'wb') as f:
            f.write(response.content)
        return True
    return False

def detect_shutter_state(image_path, angle_threshold=10):
    """检测卷帘门的开闭状态"""
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100, minLineLength=100, maxLineGap=10)

    valid_lines = []
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if angle <= angle_threshold or angle >= (90 - angle_threshold):
                valid_lines.append(line)

    num_lines = len(valid_lines)
    return "门关闭" if num_lines > 200 else "门开启"

@app.route('/detect_shutter_states', methods=['POST'])
def detect_shutter_location_api():
    data = request.get_json()
    if not data or 'images' not in data:
        return jsonify({'error': '请提供图像数据'}), 400

    images = data['images']
    angle_threshold = int(request.args.get('angle_threshold', 10))
    output_path = request.args.get('output_path', 'result')

    if not os.path.exists(output_path):
        os.makedirs(output_path)

    results = []
    for location, image_url in images.items():
        # 下载图像
        image_path = os.path.join(output_path, f"{location}.jpg")
        if not download_image(image_url, image_path):
            results.append({'location': location, 'image_url': image_url, 'state': '下载失败'})
            continue

        # 检测卷帘门状态
        state = detect_shutter_state(image_path, angle_threshold)
        results.append({'location': location, 'image_url': image_url, 'state': state})

    return jsonify(results)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
