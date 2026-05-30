import cv2
import PIL.Image
if not hasattr(PIL.Image, 'ANTIALIAS'):
    PIL.Image.ANTIALIAS = PIL.Image.LANCZOS
import easyocr
import re
from plate_ocr_utils import read_plate_from_crop, _preprocess

def test_ocr(img_path):
    img = cv2.imread(img_path)
    if img is None:
        print("Image not found")
        return

    # Try standard utils
    res = read_plate_from_crop(img)
    print(f"Standard OCR Result: {res}")

    # Try aggressive preprocessing
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Resize
    gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    # Denoise
    dist = cv2.fastNlMeansDenoising(gray, h=10)
    # Binary
    _, thresh = cv2.threshold(dist, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    cv2.imwrite('debug_thresh.png', thresh)
    
    reader = easyocr.Reader(['en'], gpu=False)
    results = reader.readtext(thresh)
    print("Aggressive OCR Results:")
    for (bbox, text, conf) in results:
        print(f"Text: {text}, Conf: {conf}")

if __name__ == "__main__":
    test_ocr('output/Det_0.png')
