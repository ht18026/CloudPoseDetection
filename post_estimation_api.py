import base64
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
import cv2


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

        return image


    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image base64 decoding failed: {str(e)}")




app = FastAPI()