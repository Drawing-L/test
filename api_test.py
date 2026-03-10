
import requests


# 指定 API 端点
api_url = 'http://127.0.0.1:5000/detect_shutter_states'

# POST 请求的示例数据
data = {
    "images": {
    "1000": "http://localhost/resource/20240927111121.jpg",
    "2000": "http://localhost/resource/20241018094237.jpg"
  }
}

# 发送 POST 请求到 API 端点
response = requests.post(api_url, json=data)

# 检查响应
if response.status_code == 200:
    result = response.json()
    print("API 响应:", result)
else:
    print(f"Error: {response.status_code}, {response.json()}")

