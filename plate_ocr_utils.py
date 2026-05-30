"""
plate_ocr_utils.py
------------------
Local license plate OCR using EasyOCR.
Replaces the defunct platerecognizer.com API.

Two modes:
  1. read_plate_from_crop(crop_img)  – OCR a pre-cropped plate region
  2. read_plate_from_rider(rider_img, lp_bbox=None)
       – If lp_bbox provided, crops that region first; then falls back
         to running OCR across the whole rider image.
"""

import re
import cv2
import numpy as np
import PIL.Image
import easyocr

# Monkeypatch for Pillow 10+ compatibility with EasyOCR
if not hasattr(PIL.Image, 'ANTIALIAS'):
    PIL.Image.ANTIALIAS = PIL.Image.LANCZOS

# Initialise once – expensive, but only paid on first import
_reader = easyocr.Reader(['en'], gpu=False, verbose=False)

# Indian plate pattern  e.g. MH12AB1234  (2L 2N 2L 4N) – lenient version
_PLATE_RE = re.compile(r'^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{3,4}$')


def _preprocess(img_bgr: np.ndarray) -> list:
    """Return a list of pre-processed images to try OCR on."""
    variants = []
    # Upscale for small crops
    h, w = img_bgr.shape[:2]
    scale = max(1, int(300 / max(h, w, 1)))
    if scale > 1:
        img_bgr = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Variant 1: Sharpening kernel
    kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    sharpened = cv2.filter2D(gray, -1, kernel)
    variants.append(sharpened)

    # Variant 2: bilateral + Otsu threshold
    denoised = cv2.bilateralFilter(gray, 11, 17, 17)
    _, otsu = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(otsu)

    # Variant 3: Dilation (good for thin characters)
    dilated = cv2.dilate(otsu, np.ones((2,2), np.uint8), iterations=1)
    variants.append(dilated)

    # Variant 4: CLAHE + adaptive threshold (handles uneven lighting)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    eq = clahe.apply(gray)
    adapt = cv2.adaptiveThreshold(eq, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)
    variants.append(adapt)

    # Variant 5: raw grey (OCR sometimes prefers this)
    variants.append(gray)

    return variants


def _run_ocr(variants: list) -> str:
    """
    Run EasyOCR on each variant and return the best-confidence plate string.
    Preference given to strings matching the Indian plate pattern.
    """
    candidates = []  # (confidence, text)

    for img in variants:
        try:
            results = _reader.readtext(img, detail=1, paragraph=False)
            for (_, text, conf) in results:
                cleaned = re.sub(r'[^A-Za-z0-9]', '', text).upper()
                if len(cleaned) >= 4:  # minimum plate length
                    candidates.append((conf, cleaned))
        except Exception:
            pass

    if not candidates:
        return None

    # Prefer strings that match the plate regex at full confidence
    plate_matches = [(c, t) for c, t in candidates if _PLATE_RE.match(t)]
    if plate_matches:
        best = max(plate_matches, key=lambda x: x[0])
        return best[1]

    # Otherwise return highest-confidence result (≥4 chars, alphanumeric)
    best = max(candidates, key=lambda x: x[0])
    return best[1] if best[0] > 0.2 else None


def read_plate_from_crop(crop_bgr: np.ndarray) -> str:
    """OCR a pre-cropped plate region (BGR numpy array). Returns plate string or None."""
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    variants = _preprocess(crop_bgr)
    return _run_ocr(variants)


def read_plate_from_rider(rider_bgr: np.ndarray, lp_bbox=None) -> str:
    """
    Read the license plate number from a rider image.

    Parameters
    ----------
    rider_bgr : np.ndarray   BGR image of the cropped rider region
    lp_bbox   : tuple|None   (x1,y1,x2,y2) within rider_bgr, or None

    Returns
    -------
    str | None  – plate text, or None if not found
    """
    if rider_bgr is None or rider_bgr.size == 0:
        return None

    # --- Strategy 1: use YOLO-detected LP bounding box ---
    if lp_bbox is not None:
        rx1, ry1, rx2, ry2 = lp_bbox
        h, w = rider_bgr.shape[:2]
        # Clamp to valid range
        rx1 = max(0, rx1)
        ry1 = max(0, ry1)
        rx2 = min(w, rx2)
        ry2 = min(h, ry2)
        if rx2 > rx1 and ry2 > ry1:
            lp_crop = rider_bgr[ry1:ry2, rx1:rx2]
            result = read_plate_from_crop(lp_crop)
            if result:
                print(f'[PlateOCR] YOLO-crop result: {result}')
                return result

    # --- Strategy 2: OCR on lower half of the rider image (plate is usually low) ---
    h, w = rider_bgr.shape[:2]
    lower_half = rider_bgr[h // 2:, :]
    result = read_plate_from_crop(lower_half)
    if result:
        print(f'[PlateOCR] Lower-half fallback result: {result}')
        return result

    # --- Strategy 3: OCR on full rider image ---
    result = read_plate_from_crop(rider_bgr)
    if result:
        print(f'[PlateOCR] Full-rider fallback result: {result}')
    return result
