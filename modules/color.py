# import os
# import cv2
# import numpy as np
# from sklearn.cluster import MiniBatchKMeans
# from scipy.spatial import KDTree
# from rembg import remove, new_session

# # ---------- 1. Expanded Palette ----------
# # We add "dark_brown" and others to bridge the gap between Black and Color.
# RAW_PALETTE = {
#     # Grayscale
#     "black": (0, 0, 0), "white": (255, 255, 255), "gray": (128, 128, 128), "charcoal": (50, 50, 50),
    
#     # Warm Colors
#     "red": (220, 20, 60), "maroon": (100, 0, 0), # Darker maroon
#     "orange": (255, 165, 0), "brown": (139, 69, 19), 
#     "dark_brown": (60, 40, 20), # <--- CRITICAL ADDITION FOR YOUR CHAIR
#     "beige": (245, 245, 220), "gold": (212, 175, 55),
    
#     # Cool Colors
#     "blue": (30, 144, 255), "navy": (0, 0, 80), # Darker navy
#     "green": (34, 139, 34), "dark_green": (0, 60, 0),
#     "purple": (128, 0, 128), "yellow": (255, 215, 0),
#     "pink": (255, 105, 180), "cyan": (0, 255, 255),
# }

# # Map specific palette keys to simple output names
# DISPLAY_MAP = {
#     "dark_brown": "brown",
#     "charcoal": "black", # or gray, depending on preference
#     "dark_green": "green",
#     "navy": "blue"
# }

# def _setup_palette_search():
#     names = []
#     lab_values = []
#     for name, rgb in RAW_PALETTE.items():
#         rgb_arr = np.uint8([[list(rgb[::-1])]]) 
#         lab_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_BGR2LAB)[0, 0]
#         names.append(name)
#         lab_values.append(lab_arr.astype(float))
#     tree = KDTree(lab_values)
#     return names, tree, np.array(lab_values)

# PALETTE_NAMES, PALETTE_TREE, PALETTE_LABS = _setup_palette_search()
# REMBG_SESSION = new_session(model_name="u2netp") 

# # ---------- Hyperparameters ----------
# SPECULAR_L_THRESHOLD = 220 # Lowered slightly to catch more glare on plastic
# MIN_CHROMA_FOR_COLOR = 6.0 # If chroma > 6, we try to avoid saying "Black/Gray"

# def preprocess_image_with_rembg(img):
#     h, w = img.shape[:2]
#     if max(h, w) > 800:
#         scale = 800.0 / max(h, w)
#         img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

#     # Remove Background
#     result_bgra = remove(img, session=REMBG_SESSION)
#     alpha = result_bgra[:, :, 3]
    
#     # Create Mask
#     object_mask = alpha > 10
#     if object_mask.sum() < 100: return None, None

#     bgr_part = result_bgra[:, :, :3]
#     lab_img = cv2.cvtColor(bgr_part, cv2.COLOR_BGR2LAB)
    
#     # Filter Glare (L channel)
#     L = lab_img[:, :, 0]
#     non_specular_mask = L < SPECULAR_L_THRESHOLD
    
#     final_mask = object_mask & non_specular_mask
#     return lab_img, final_mask

# def get_dominant_color(image_path, k=3):
#     if not os.path.exists(image_path): return "unknown"
#     img = cv2.imread(image_path)
#     if img is None: return "unknown"

#     lab_img, valid_mask = preprocess_image_with_rembg(img)

#     # Fallback if rembg fails
#     if lab_img is None:
#         lab_img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
#         h, w = lab_img.shape[:2]
#         cy, cx = h // 2, w // 2
#         y1, x1 = cy - int(h*0.2), cx - int(w*0.2)
#         valid_mask = np.zeros((h, w), dtype=bool)
#         valid_mask[y1:y1+int(h*0.4), x1:x1+int(w*0.4)] = True

#     pixels = lab_img[valid_mask].reshape(-1, 3).astype(float)
#     if pixels.shape[0] == 0: return "unknown"

#     if pixels.shape[0] > 3000:
#         indices = np.random.choice(pixels.shape[0], 3000, replace=False)
#         pixels = pixels[indices]

#     try:
#         clt = MiniBatchKMeans(n_clusters=k, batch_size=256, random_state=42, n_init=3)
#         labels = clt.fit_predict(pixels)
#         centers = clt.cluster_centers_
#     except:
#         return "unknown"

#     unique, counts = np.unique(labels, return_counts=True)
#     total_count = sum(counts)
    
#     clusters = []
#     for i in range(len(unique)):
#         idx = unique[i]
#         prop = counts[i] / total_count
#         center_lab = centers[idx]
        
#         # Calculate basic metrics
#         chroma = np.sqrt(center_lab[1]**2 + center_lab[2]**2)
        
#         # Query closest color (Get top 3 candidates to handle the black issue)
#         # k=3 returns the 3 closest palette colors
#         dists, p_idxs = PALETTE_TREE.query(center_lab, k=3)
        
#         best_name = PALETTE_NAMES[p_idxs[0]]
#         best_dist = dists[0]
        
#         # --- THE BLACK GUARD ---
#         # If the math says "Black/Gray" but the pixel actually has color (Chroma > X),
#         # we look at the 2nd or 3rd closest color instead.
#         if best_name in ["black", "gray", "charcoal", "white", "silver"]:
#             if chroma > MIN_CHROMA_FOR_COLOR:
#                 # Iterate through the 2nd and 3rd closest options
#                 for j in range(1, 3): 
#                     alt_name = PALETTE_NAMES[p_idxs[j]]
#                     alt_dist = dists[j]
#                     # If the alternative is a real color and is 'close enough'
#                     if alt_name not in ["black", "gray", "charcoal", "white", "silver"]:
#                         # Check if the distance isn't absurdly far (e.g. < 60 units)
#                         if alt_dist < 60: 
#                             best_name = alt_name
#                             best_dist = alt_dist
#                             break # We found a color match!

#         clusters.append({
#             "prop": prop, 
#             "lab": center_lab, 
#             "name": best_name, 
#             "dist": best_dist, 
#             "chroma": chroma
#         })

#     clusters.sort(key=lambda x: x["prop"], reverse=True)
#     top = clusters[0]

#     # Resolve final name (e.g. "dark_brown" -> "brown")
#     final_name = DISPLAY_MAP.get(top["name"], top["name"])
    
#     return final_name

# if __name__ == "__main__":
#     # This should now return "brown"
#     print(get_dominant_color("D:/Capstone/Final/temp/temp_cropped.jpg"))




























import os
import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from scipy.spatial import KDTree
from rembg import remove, new_session

# ---------- 1. Expanded Palette ----------
RAW_PALETTE = {
    # Grayscale
    "black": (0, 0, 0), "white": (255, 255, 255), "gray": (128, 128, 128), "charcoal": (50, 50, 50),
    
    # Warm Colors
    "red": (220, 20, 60), "maroon": (100, 0, 0), 
    "orange": (255, 165, 0), "brown": (139, 69, 19), 
    "dark_brown": (60, 40, 20), 
    "beige": (245, 245, 220), "gold": (212, 175, 55),
    
    # Cool Colors
    "blue": (30, 144, 255), "navy": (0, 0, 80), 
    "green": (34, 139, 34), "dark_green": (0, 60, 0),
    "purple": (128, 0, 128), "yellow": (255, 215, 0),
    "pink": (255, 105, 180), "cyan": (0, 255, 255),
}

# Map specific palette keys to simple output names
DISPLAY_MAP = {
    "dark_brown": "brown",
    "charcoal": "black", 
    "dark_green": "green",
    "navy": "blue", 
    "maroon": "red" 
}

def _setup_palette_search():
    names = []
    lab_values = []
    for name, rgb in RAW_PALETTE.items():
        rgb_arr = np.uint8([[list(rgb[::-1])]]) 
        lab_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_BGR2LAB)[0, 0]
        names.append(name)
        lab_values.append(lab_arr.astype(float))
    tree = KDTree(lab_values)
    return names, tree, np.array(lab_values)

# Initialize Global Resources
PALETTE_NAMES, PALETTE_TREE, PALETTE_LABS = _setup_palette_search()
REMBG_SESSION = new_session(model_name="u2netp") 

# ---------- Hyperparameters ----------
SPECULAR_L_THRESHOLD = 220 
MIN_CHROMA_FOR_COLOR = 6.0 

def preprocess_image_with_rembg(img):
    h, w = img.shape[:2]
    if max(h, w) > 800:
        scale = 800.0 / max(h, w)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    # Remove Background
    result_bgra = remove(img, session=REMBG_SESSION)
    alpha = result_bgra[:, :, 3]
    
    # Create Mask
    object_mask = alpha > 10
    if object_mask.sum() < 100: return None, None

    bgr_part = result_bgra[:, :, :3]
    lab_img = cv2.cvtColor(bgr_part, cv2.COLOR_BGR2LAB)
    
    # Filter Glare (L channel)
    L = lab_img[:, :, 0]
    non_specular_mask = L < SPECULAR_L_THRESHOLD
    
    final_mask = object_mask & non_specular_mask
    return lab_img, final_mask

def get_dominant_color(image_path, k=3):
    """
    Main entry point for color detection.
    Returns: str (color name)
    """
    if not os.path.exists(image_path): return "unknown"
    img = cv2.imread(image_path)
    if img is None: return "unknown"

    lab_img, valid_mask = preprocess_image_with_rembg(img)

    # Fallback if rembg fails
    if lab_img is None:
        lab_img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        h, w = lab_img.shape[:2]
        cy, cx = h // 2, w // 2
        y1, x1 = cy - int(h*0.2), cx - int(w*0.2)
        valid_mask = np.zeros((h, w), dtype=bool)
        valid_mask[y1:y1+int(h*0.4), x1:x1+int(w*0.4)] = True

    pixels = lab_img[valid_mask].reshape(-1, 3).astype(float)
    if pixels.shape[0] == 0: return "unknown"

    if pixels.shape[0] > 3000:
        indices = np.random.choice(pixels.shape[0], 3000, replace=False)
        pixels = pixels[indices]

    try:
        clt = MiniBatchKMeans(n_clusters=k, batch_size=256, random_state=42, n_init=3)
        labels = clt.fit_predict(pixels)
        centers = clt.cluster_centers_
    except:
        return "unknown"

    unique, counts = np.unique(labels, return_counts=True)
    total_count = sum(counts)
    
    clusters = []
    for i in range(len(unique)):
        idx = unique[i]
        prop = counts[i] / total_count
        center_lab = centers[idx]
        
        chroma = np.sqrt(center_lab[1]**2 + center_lab[2]**2)
        dists, p_idxs = PALETTE_TREE.query(center_lab, k=3)
        
        best_name = PALETTE_NAMES[p_idxs[0]]
        best_dist = dists[0]
        
        # --- THE BLACK GUARD ---
        if best_name in ["black", "gray", "charcoal", "white", "silver"]:
            if chroma > MIN_CHROMA_FOR_COLOR:
                for j in range(1, 3): 
                    alt_name = PALETTE_NAMES[p_idxs[j]]
                    alt_dist = dists[j]
                    if alt_name not in ["black", "gray", "charcoal", "white", "silver"]:
                        if alt_dist < 60: 
                            best_name = alt_name
                            best_dist = alt_dist
                            break 

        clusters.append({
            "prop": prop, 
            "lab": center_lab, 
            "name": best_name, 
            "dist": best_dist, 
            "chroma": chroma
        })

    clusters.sort(key=lambda x: x["prop"], reverse=True)
    top = clusters[0]

    # Resolve final name (e.g. "dark_brown" -> "brown")
    final_name = DISPLAY_MAP.get(top["name"], top["name"])
    
    return final_name