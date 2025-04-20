import base64
import time

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
import cv2
import tensorflow as tf
import logging
import traceback

log = logging.getLogger(__name__)
model = 'movenet-full-256.tflite'


class ImageRequest(BaseModel):
    id: str
    image: str


class KeyPointResponse(BaseModel):
    id: str
    count: int
    boxes: list[dict]
    keypoints: list[list[list[float]]]
    speed_preprocess: float
    speed_inference: float
    speed_postprocess: float


def base64_decode(img_b64_str):
    try:
        image_bytes = base64.b64decode(img_b64_str)
        image_np = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(image_np, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Invalid image base64 string")
        return image
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image base64 decoding failed: {str(e)}")


def predict_key_point(model, src_img):
    """Detects pose using Movenet and returns keypoints and annotated image."""
    interpreter = tf.lite.Interpreter(model_path=model)
    interpreter.allocate_tensors()

    # Get input and output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    img = src_img
    # Resize and normalize the image
    img_height, img_width, _ = img.shape
    input_shape = input_details[0]['shape'][1:3]  # Get expected input size
    resized_image = cv2.resize(img, input_shape)
    input_data = np.expand_dims(resized_image, axis=0).astype(np.float32) / 255.0

    # Perform inference
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()

    # Extract keypoints
    keypoints_output = interpreter.get_tensor(output_details[0]['index'])  # Shape: (1, 17, 3)
    # print(keypoints_output)
    keypoints = keypoints_output[0]  # Shape: (17, 3) - 17 keypoints, (y, x, confidence)
    return keypoints


app = FastAPI()


@app.post("/api/pose-estimation")
async def pose_estimation(request: ImageRequest):
    log.info("Start preprocessing...")
    preprocess_init = time.time()
    try:
        image = base64_decode(request.image)
    except Exception as e:
        raise e
    preprocess_time = time.time() - preprocess_init
    log.info(f"Preprocessing finished. Tasken time: {preprocess_time}")

    log.info("Start inferencing...")
    inference_init = time.time()
    keypoints = predict_key_point(model, image)
    inference_time = time.time() - inference_init
    log.info(f"Inferencing finished. Taken time: {inference_time}")

    postprocess_init = time.time()
    # response = KeyPointResponse(
    #     id=request.id,
    #     count=1,
    #     boxes=boxes,
    #     keypoints=keypoints,
    #     speed_preprocess=preprocess_time,
    #     speed_inference=inference_time,
    #     speed_postprocess=time.time() - postprocess_init,
    # )

    # return response


