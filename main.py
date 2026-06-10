"""
OCR Microservice — Tesseract + FastAPI
يستقبل صورة تحاليل ويرجع القيم كـ JSON
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pytesseract
from PIL import Image
import re
import cv2
import numpy as np
import os

import platform
if platform.system() == "Windows":
    _TESS_PATHS = [
        r'C:/Program Files/Tesseract-OCR/tesseract.exe',
        r'C:/Program Files (x86)/Tesseract-OCR/tesseract.exe',
        r'C:/Users/Original/AppData/Local/Programs/Tesseract-OCR/tesseract.exe',
    ]
    for _p in _TESS_PATHS:
        if os.path.exists(_p):
            pytesseract.pytesseract.tesseract_cmd = _p
            break

app = FastAPI(
    title="Medical Labs OCR Service",
    description="Extract lab values from medical report images",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Lab patterns ───────────────────────────────────────────────────────────────
LAB_PATTERNS = {
    # ── CBC (Complete Blood Count) ────────────────────────────────────────────
    "LBXWBCSI": [
        r"total\s*leucocyte\s*count[\s:]+(\d+\.?\d*)",
        r"wbc[\s:]+(\d+\.?\d*)",
        r"white\s*blood\s*cell[\s:]+(\d+\.?\d*)",
        r"leukocytes?[\s:]+(\d+\.?\d*)",
    ],
    "LBXRBCSI": [
        r"red\s*cell\s*count[\s:]+(\d+\.?\d*)",
        r"rbc[\s:]+(\d+\.?\d*)",
        r"red\s*blood\s*cell[\s:]+(\d+\.?\d*)",
    ],
    "LBXHGB": [
        r"h(?:a?e)?moglobin[\s:]+(\d+\.?\d*)",
        r"\bhgb[\s:]+(\d+\.?\d*)",
        r"\bhb[\s:]+(\d+\.?\d*)",
    ],
    "LBXMCVSI": [
        r"\bmcv[\s:]+(\d+\.?\d*)",
        r"mean\s*corp(?:uscular)?\s*vol(?:ume)?[\s:]+(\d+\.?\d*)",
    ],
    "LBXPLTSI": [
        r"platelet\s*count[\s:]+(\d+\.?\d*)",
        r"\bplt[\s:]+(\d+\.?\d*)",
        r"thrombocytes?[\s:]+(\d+\.?\d*)",
    ],

    # ── السكر ─────────────────────────────────────────────────────────────────
    "LBXGLU": [
        r"(?:fasting\s*)?(?:blood\s*)?glucose[\s:]+(\d+\.?\d*)",
        r"\bfbs[\s:]+(\d+\.?\d*)",
        r"blood\s*sugar[\s:]+(\d+\.?\d*)",
    ],
    "LBXGH": [
        r"hba1c[\s:]+(\d+\.?\d*)",
        r"glycated[\s:]+(\d+\.?\d*)",
        r"\ba1c[\s:]+(\d+\.?\d*)",
    ],
    "LBXIN": [
        r"insulin[\s:]+(\d+\.?\d*)",
    ],

    # ── دهنيات الدم ───────────────────────────────────────────────────────────
    "LBXSCH": [
        r"total\s*cholesterol[\s:]+(\d+\.?\d*)",
        r"cholesterol[\s:]+(\d+\.?\d*)",
    ],
    "LBDHDD": [
        r"hdl[\s:\-]+(\d+\.?\d*)",
        r"hdl.cholesterol[\s:]+(\d+\.?\d*)",
    ],
    "LBDLDL": [
        r"ldl[\s:\-]+(\d+\.?\d*)",
        r"ldl.cholesterol[\s:]+(\d+\.?\d*)",
    ],
    "LBXTR": [
        r"triglycerides?[\s:]+(\d+\.?\d*)",
        r"\btg[\s:]+(\d+\.?\d*)",
    ],

    # ── ضغط الدم ─────────────────────────────────────────────────────────────
    "BPXSY1": [
        r"systolic[\s:]+(\d+\.?\d*)",
        r"bp[\s:]+(\d+)/\d+",
        r"blood\s*pressure[\s:]+(\d+)/\d+",
    ],
    "BPXDI1": [
        r"diastolic[\s:]+(\d+\.?\d*)",
        r"bp[\s:]+\d+/(\d+)",
        r"blood\s*pressure[\s:]+\d+/(\d+)",
    ],

    # ── وظائف الكبد ───────────────────────────────────────────────────────────
    "LBXSATSI": [
        r"\balt[\s:]+(\d+\.?\d*)",
        r"sgpt[\s:]+(\d+\.?\d*)",
        r"alanine.transaminase[\s:]+(\d+\.?\d*)",
    ],
    "LBXSASSI": [
        r"\bast[\s:]+(\d+\.?\d*)",
        r"sgot[\s:]+(\d+\.?\d*)",
        r"aspartate.transaminase[\s:]+(\d+\.?\d*)",
    ],
    "LBXSGTSI": [
        r"\bggt[\s:]+(\d+\.?\d*)",
        r"gamma.gt[\s:]+(\d+\.?\d*)",
    ],
    "LBXSTB": [
        r"(?:total\s*)?bilirubin[\s:]+(\d+\.?\d*)",
        r"t\.?\s*bili[\s:]+(\d+\.?\d*)",
    ],
    "LBXSAL": [
        r"\balbumin[\s:]+(\d+\.?\d*)",
        r"\balb[\s:]+(\d+\.?\d*)",
    ],

    # ── وظائف الكلى ──────────────────────────────────────────────────────────
    "LBXSCR": [
        r"creatinine[\s:]+(\d+\.?\d*)",
        r"\bcr[\s:]+(\d+\.?\d*)",
    ],
    "VNEGFR": [
        r"e?gfr[\s:]+(\d+\.?\d*)",
    ],
    "LBXSBU": [
        r"\bbun[\s:]+(\d+\.?\d*)",
        r"blood\s*urea[\s:]+(\d+\.?\d*)",
        r"\burea[\s:]+(\d+\.?\d*)",
    ],
    "LBXSUA": [
        r"uric\s*acid[\s:]+(\d+\.?\d*)",
    ],

    # ── مؤشرات التهاب ─────────────────────────────────────────────────────────
    "LBXCRP": [
        r"\bcrp[\s:]+(\d+\.?\d*)",
        r"c.reactive\s*protein[\s:]+(\d+\.?\d*)",
    ],

    # ── مؤشرات الجسم ─────────────────────────────────────────────────────────
    "BMXBMI": [
        r"\bbmi[\s:]+(\d+\.?\d*)",
        r"body\s*mass\s*index[\s:]+(\d+\.?\d*)",
    ],
    "BMXWT": [
        r"weight[\s:]+(\d+\.?\d*)\s*kg",
    ],
    "BMXHT": [
        r"height[\s:]+(\d+\.?\d*)\s*cm",
    ],
}


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """تحسين جودة الصورة"""
    nparr  = np.frombuffer(image_bytes, np.uint8)
    img    = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    gray   = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # تكبير ×2
    h, w   = gray.shape
    gray   = cv2.resize(gray, (w*2, h*2), interpolation=cv2.INTER_CUBIC)

    # CLAHE — أحسن من equalizeHist للورق
    clahe  = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray   = clahe.apply(gray)

    # Denoise
    gray   = cv2.fastNlMeansDenoising(gray, h=10)

    # Threshold
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def extract_text(image_bytes: bytes) -> str:
    """OCR — إنجليزي فقط لورق التحاليل"""
    processed = preprocess_image(image_bytes)
    pil_img   = Image.fromarray(processed)

    # eng فقط — أدق للأرقام والكلمات الطبية
    config    = r'--oem 3 --psm 6 -l eng'
    text      = pytesseract.image_to_string(pil_img, config=config)
    return text


def parse_labs(text: str) -> dict:
    labs      = {}
    text_low  = text.lower()

    for lab_name, patterns in LAB_PATTERNS.items():
        for pattern in patterns:
            match = re.search(pattern, text_low, re.IGNORECASE)
            if match:
                try:
                    value = float(match.group(1))
                    labs[lab_name] = value
                    break
                except (ValueError, IndexError):
                    continue
    return labs


@app.post("/ocr/extract")
async def extract_labs_from_image(file: UploadFile = File(...)):
    allowed = ["image/jpeg", "image/png", "image/jpg", "image/tiff", "image/bmp"]
    if file.content_type not in allowed:
        raise HTTPException(400, f"File type not supported. Use JPG or PNG.")

    image_bytes = await file.read()
    raw_text    = extract_text(image_bytes)
    labs        = parse_labs(raw_text)

    return {
        "success"   : True,
        "labs_found": len(labs),
        "labs"      : labs,
        "raw_text"  : raw_text,
        "message"   : f"Extracted {len(labs)} lab values from image"
    }


@app.get("/health")
def health():
    return {"status": "ok", "service": "OCR Medical Labs v2"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)