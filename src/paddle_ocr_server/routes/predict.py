import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from ..services.ocr import predict as ocr_predict

router = APIRouter()


@router.post("/predict")
async def predict(
    file: UploadFile = File(...),  # noqa: B008
    language: str = Form("japan"),
):
    image_bytes = await file.read()
    image = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image")

    try:
        results = ocr_predict(image, image_bytes, language)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error

    return results


@router.get("/health")
async def health():
    return {"status": "ok"}
