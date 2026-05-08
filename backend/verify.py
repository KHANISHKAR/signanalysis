import os
import cv2
import torch
import torch.nn.functional as F
import numpy as np

# Adjust imports to find models package
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "models"))
from signet import SigNet

signet_model = None
THRESHOLD = 0.75

def load_signet():
    global signet_model
    if signet_model is None:
        signet_model = SigNet()
        weights_path = os.path.join(os.path.dirname(__file__), "..", "models", "signet_weights.pth")
        if os.path.exists(weights_path):
            try:
                signet_model.load_state_dict(torch.load(weights_path, map_location=torch.device('cpu')))
            except Exception as e:
                print(f"Warning: could not load weights: {e}")
        else:
            print("Warning: signet_weights.pth not found. Using untrained weights.")
        signet_model.eval()
        
def preprocess_for_signet(img: np.ndarray):
    # resize to (155, 220), grayscale, normalize -> tensor
    # If already grayscale, skip cvtColor
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
    img = cv2.resize(img, (220, 155)) # OpenCV uses (width, height)
    img = img.astype(np.float32) / 255.0
    # Shape should be (1, 1, 155, 220)
    tensor = torch.tensor(img).unsqueeze(0).unsqueeze(0)
    return tensor

def verify_signature(sig_crop: np.ndarray, reference_dir: str) -> dict:
    load_signet()
    
    if not os.path.exists(reference_dir):
        return {"verdict": "No references", "confidence": 0, "matched_ref": "", "all_scores": []}
        
    refs = [f for f in os.listdir(reference_dir) if f.endswith('.png')]
    if len(refs) == 0:
        return {"verdict": "No references", "confidence": 0, "matched_ref": "", "all_scores": []}
        
    # 2. Preprocess sig_crop
    query_tensor = preprocess_for_signet(sig_crop)
    
    # 3. Compute embedding
    with torch.no_grad():
        E_query = signet_model.forward_one(query_tensor)
        
    scores = []
    
    # 4. Loop over refs
    for ref_file in refs:
        ref_path = os.path.join(reference_dir, ref_file)
        ref_img = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
        if ref_img is None:
            continue
            
        ref_tensor = preprocess_for_signet(ref_img)
        
        with torch.no_grad():
            E_ref = signet_model.forward_one(ref_tensor)
            sim = F.cosine_similarity(E_query, E_ref).item()
            
        name = ref_file.replace(".png", "")
        scores.append({"name": name, "score": sim, "raw_sim": sim})
        
    if not scores:
         return {"verdict": "No references", "confidence": 0, "matched_ref": "", "all_scores": []}
         
    # 5. Find best match
    best_match = max(scores, key=lambda x: x["score"])
    
    # 6. Confidence score calculation
    raw_sim = best_match["score"]
    confidence = (raw_sim + 1) / 2 * 100
    
    # 7. Verdict threshold
    if confidence >= THRESHOLD * 100:
        verdict = "Legit"
    else:
        verdict = "Forged"
        
    return {
        "verdict": verdict,
        "confidence": confidence,
        "matched_ref": best_match["name"],
        "all_scores": [{"name": s["name"], "score": (s["score"] + 1) / 2} for s in scores]
    }
