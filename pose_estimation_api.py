import base64
import os
import time
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Depends
from pydantic import BaseModel
import cv2
import tensorflow as tf
import logging

log = logging.getLogger(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'movenet-full-256.tflite')
model_instance = None  # Global variable to store the model instance


def load_model():
    global model_instance
    if model_instance is None:  # Initialize only once
        model_instance = tf.lite.Interpreter(model_path=MODEL_PATH)
        model_instance.allocate_tensors()
    return model_instance


class ImageRequest(BaseModel):
    id: str
    image: str


class ImageResponse(BaseModel):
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


def base64_encode(img):
    try:

        _, buffer = cv2.imencode('.jpg', img)
        img_b64_str = base64.b64encode(buffer).decode('utf-8')
        if img_b64_str is None:
            raise ValueError("Invalid image base64 string")
        return img_b64_str
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image base64 encoding failed: {str(e)}")


def predict_key_point(model, src_img):
    """Detects pose using Movenet and returns keypoints and annotated image."""
    interpreter = model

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
    keypoints = keypoints_output.squeeze()  # Shape: (17, 3) - 17 keypoints, (y, x, confidence)

    count = 0
    boxes = []
    if keypoints is not None:
        x = [kp[1] for kp in keypoints]
        y = [kp[0] for kp in keypoints]

        x_min = min(x) * img_width
        x_max = max(x) * img_width

        y_min = min(y) * img_height
        y_max = max(y) * img_height

        boxes.append({
            "x": int(x_min),
            "y": int(y_min),
            "width": int(x_max - x_min),
            "height": int(y_max - y_min),
            "probability": 1
            # For the probability, set it to 1 since you're using key points. You can assume an object has been 100% detected.
        })
        count = 1

    return keypoints_output[0], boxes, count


def predict_annotated_image(model, src_img):
    """Detects pose using Movenet and returns keypoints and annotated image."""
    interpreter = model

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

    # Annotate the image
    annotated_image = img.copy()  # Important: draw on a copy

    # Connect the keypoints (example connections - customize as needed)
    connections = [
        (5, 6), (5, 11), (6, 12), (11, 12), (5, 7), (6, 8), (7, 9), (8, 10),
        (11, 13), (12, 14), (13, 15), (14, 16)
    ]

    for kp in keypoints[0]:
        #   print(f"{kp}")
        y, x, confidence = kp
        #   if confidence > 0.5:  # Adjust confidence threshold as needed
        x_coord = int(x * img_width)
        y_coord = int(y * img_height)
        cv2.circle(annotated_image, (x_coord, y_coord), 5, (0, 255, 0), -1)  # Green circles

    for start, end in connections:
        y1, x1, c1 = keypoints[0][start]
        y2, x2, c2 = keypoints[0][end]
        # if c1 > 0.3 and c2 > 0.3: # enable confidence if necessary
        x1_coord = int(x1 * img_width)
        y1_coord = int(y1 * img_height)
        x2_coord = int(x2 * img_width)
        y2_coord = int(y2 * img_height)
        cv2.line(annotated_image, (x1_coord, y1_coord), (x2_coord, y2_coord), (0, 0, 255), 2)  # Red lines
    # cv2.imwrite(dst_img, annotated_image)
    return annotated_image


app = FastAPI()


@app.post("/api/pose-estimation")
async def pose_estimation(request: ImageRequest, model: tf.lite.Interpreter = Depends(load_model)):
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
    keypoints, boxes, count = predict_key_point(model, image)
    inference_time = time.time() - inference_init
    log.info(f"Inferencing finished. Taken time: {inference_time}")

    postprocess_init = time.time()
    log.info("Start postprocessing...")
    response = KeyPointResponse(
        id=request.id,
        count=count,
        boxes=boxes,
        keypoints=keypoints,
        speed_preprocess=preprocess_time,
        speed_inference=inference_time,
        speed_postprocess=time.time() - postprocess_init,
    )
    log.info(f"Postprocessing finished. All jobs done!")
    return response


@app.post("/api/pose-estimation-annotated")
async def pose_estimation_annotated(request: ImageRequest, model: tf.lite.Interpreter = Depends(load_model)):
    preprocess_init = time.time()
    try:
        image = base64_decode(request.image)
    except Exception as e:
        raise e
    preprocess_time = time.time() - preprocess_init
    log.info(f"Preprocessing finished. Tasken time: {preprocess_time}")

    log.info("Start inferencing...")
    inference_init = time.time()
    annotated_img = predict_annotated_image(model, image)
    inference_time = time.time() - inference_init
    log.info(f"Inferencing finished. Taken time: {inference_time}")

    log.info("Start postprocessing...")
    img_str = base64_encode(annotated_img)
    response = ImageResponse(
        id=request.id,
        image=img_str,
    )
    log.info(f"Postprocessing finished. All jobs done!")
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=60000)
