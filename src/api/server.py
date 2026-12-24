"""
api/server.py
-------------
FastAPI application for VerifyLens.
"""

import logging
import traceback
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from src.api.models import VerificationResponse
from src.api.pipeline import pipeline
from src.decision.engine import REVIEW
from src.decision.reasons import reason
from src.utils.config import config
from src.utils.image_utils import load_image

logger = logging.getLogger("verifylens")

app = FastAPI(
    title="VerifyLens API",
    description="Multimodal KYC Identity Verification",
    version="1.1.0",
)


async def _read_image(upload: UploadFile, label: str):
    data = await upload.read()
    if len(data) > config.api.max_image_size_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"{label} is larger than {config.api.max_image_size_mb} MB")
    try:
        return load_image(data)
    except Exception:
        raise HTTPException(status_code=400, detail=f"{label} is not a readable image") from None


@app.post("/verify", response_model=VerificationResponse)
async def verify_identity(
    id_image: UploadFile = File(..., description="Image of the ID document"),
    selfie_image: UploadFile = File(..., description="Selfie image of the user"),
    second_id_image: Optional[UploadFile] = File(None, description="Optional second ID document to cross-check"),
):
    """
    Submit an ID document (optionally two) and a selfie to verify identity.
    """
    id_img = await _read_image(id_image, "id_image")
    selfie_img = await _read_image(selfie_image, "selfie_image")
    second_img = await _read_image(second_id_image, "second_id_image") if second_id_image else None
    try:
        return VerificationResponse(**await pipeline.run(id_img, selfie_img, second_img))
    except Exception as e:
        # A failure on our side must never reject an applicant: send them to a person.
        # The exception text is not logged or returned because it can contain document data.
        logger.error("verification failed: %s\n%s", type(e).__name__, "".join(traceback.format_tb(e.__traceback__)))
        body = VerificationResponse(status="error", verdict=REVIEW, confidence=0.0, reasons=[reason("SYSTEM_ERROR").to_dict()],
                                    error_message="Processing failed")
        return JSONResponse(status_code=500, content=body.model_dump())


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}
