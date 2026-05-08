import cv2
import numpy as np

def detect_regions(image: np.ndarray) -> dict:
    # Inverse binary image for connected components (text is white on black)
    inv_image = cv2.bitwise_not(image)
    
    # 1. Connected components analysis
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(inv_image, connectivity=8)
    
    # 2. Filter noise
    valid_blobs = []
    for i in range(1, num_labels): # Skip background
        x, y, w, h, area = stats[i]
        if area > 100:
            valid_blobs.append((x, y, w, h, area))
            
    if not valid_blobs:
        return {
            "text_crop": image,
            "sig_crop": image,
            "sig_bbox": {"x": 0, "y": 0, "w": image.shape[1], "h": image.shape[0]}
        }
    
    img_h, img_w = image.shape
    
    sig_blob = None
    text_blobs = []
    
    # 3. Classify regions
    for blob in valid_blobs:
        x, y, w, h, area = blob
        aspect_ratio = w / float(h) if h > 0 else 0
        
        # Signature: lower 40% of document, aspect ratio 2:1 to 8:1
        is_lower_40 = y > img_h * 0.6
        if is_lower_40 and 2.0 <= aspect_ratio <= 8.0:
            if sig_blob is None or area > sig_blob[4]: # Keep largest candidate
                sig_blob = blob
        else:
            text_blobs.append(blob)
            
    # 4. Fallback for signature
    if sig_blob is None:
        # bottom-right quadrant: x: 50%, y: 70%, w: 50%, h: 30%
        x = img_w // 2
        y = int(img_h * 0.7)
        w = img_w // 2
        h = int(img_h * 0.3)
        # Prevent out of bounds
        y = min(y, img_h - 1)
        h = min(h, img_h - y)
        sig_blob = (x, y, w, h, w*h)
        sig_crop = image[y:y+h, x:x+w]
        sig_bbox = {"x": x, "y": y, "w": w, "h": h}
    else:
        x, y, w, h, _ = sig_blob
        padding = 10
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(img_w, x + w + padding)
        y2 = min(img_h, y + h + padding)
        sig_crop = image[y1:y2, x1:x2]
        sig_bbox = {"x": x1, "y": y1, "w": x2-x1, "h": y2-y1}
        
    # 5. Merge text blobs
    if text_blobs:
        tx1 = min([b[0] for b in text_blobs])
        ty1 = min([b[1] for b in text_blobs])
        tx2 = max([b[0] + b[2] for b in text_blobs])
        ty2 = max([b[1] + b[3] for b in text_blobs])
        tx1 = max(0, tx1 - 10)
        ty1 = max(0, ty1 - 10)
        tx2 = min(img_w, tx2 + 10)
        ty2 = min(img_h, ty2 + 10)
        text_crop = image[ty1:ty2, tx1:tx2]
    else:
        text_crop = image
        
    return {
        "text_crop": text_crop,
        "sig_crop": sig_crop,
        "sig_bbox": sig_bbox
    }
