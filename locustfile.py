import random
import base64
import os
from locust import HttpUser, task, between


image_folder = "./images/"
image_list = [os.path.join(image_folder, img) for img in os.listdir(image_folder) if img.endswith(".jpg")]

def load_random_image_base64():
    img_path = random.choice(image_list)
    with open(img_path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')

class PoseEstimationUser(HttpUser):
    wait_time = between(0.5, 1.5)

    @task(5)
    def pose_estimation(self):
        img_b64 = load_random_image_base64()
        payload = {
            "id": str(random.randint(100000, 999999)),
            "image": img_b64,
        }
        self.client.post("/api/pose-estimation", json=payload)

    @task(5)
    def pose_estimation_annotated(self):
        img_b64 = load_random_image_base64()
        payload = {
            "id": str(random.randint(100000, 999999)),
            "image": img_b64,
        }
        self.client.post("/api/pose-estimation-annotated", json=payload)
