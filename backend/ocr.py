import numpy as np
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import cv2

processor = None
model = None

def load_ocr_model():
    global processor, model
    if processor is None or model is None:
        try:
            processor = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten")
            model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten")
        except Exception as e:
            print(f"Error loading OCR model: {e}")

def extract_text(image: np.ndarray) -> str:
    global processor, model
    load_ocr_model()
    
    if processor is None or model is None:
        return "Model not loaded."
        
    # Convert numpy image (grayscale) to PIL Image (RGB)
    pil_img = Image.fromarray(image).convert("RGB")
    
    # 7. Split into horizontal strips (~60px)
    w, h = pil_img.size
    strip_height = 60
    
    extracted_lines = []
    
    if h > strip_height * 1.5:
        # Simplified row splitting: naive slicing
        for i in range(0, h, strip_height):
            box = (0, i, w, min(i + strip_height, h))
            strip = pil_img.crop(box)
            
            # Run through processor
            pixel_values = processor(strip, return_tensors="pt").pixel_values
            generated_ids = model.generate(pixel_values)
            text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            if text.strip():
                extracted_lines.append(text)
    else:
        pixel_values = processor(pil_img, return_tensors="pt").pixel_values
        generated_ids = model.generate(pixel_values)
        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        extracted_lines.append(text)
        
    return "\n".join(extracted_lines)
