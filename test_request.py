import requests

url = "http://localhost:5000/predict"
file_path = r"e:\project\dataset\not_fatigued\not_fatigued_0.wav"

with open(file_path, "rb") as f:
    files = {"audio": ("not_fatigued_0.wav", f, "audio/wav")}
    response = requests.post(url, files=files)

print("Status Code:", response.status_code)
print("Response JSON:", response.json())
