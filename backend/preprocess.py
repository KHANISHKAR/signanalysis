import cv2
import numpy as np
import math

def preprocess_image(image_path: str) -> np.ndarray:
    # 1. Load image using OpenCV
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not load image")
        
    # 2. Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 3. Deskew: compute skew angle and rotate
    # Finding lines using Hough transform
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=100, maxLineGap=10)
    
    angle = 0.0
    if lines is not None:
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
            # Keep angles near horizontal
            if -45 < ang < 45:
                angles.append(ang)
        if len(angles) > 0:
            angle = np.median(angles)
            
    if abs(angle) > 0:
        (h, w) = gray.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        gray = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        
    # 4. Denoise
    # For grayscale
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10)
    
    # 5. Binarise: Otsu's thresholding
    # Applying Gaussian blur before Otsu can help
    blur = cv2.GaussianBlur(denoised, (5,5), 0)
    _, binarised = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    return binarised
