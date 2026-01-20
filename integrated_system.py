# --- Integrated System: Object + Material + Color + Height ---
import os
import cv2
import numpy as np
from ultralytics import YOLO

# ------------------------------------------------------------
# IMPORTS
# ------------------------------------------------------------
# 1. Color: Using the new 'get_dominant_color' (returns string)
from modules.color import get_dominant_color 
# 2. Material
from modules.inference import predict_material
# 3. Height: This is now the ONLY place detection happens
from modules.measure import estimate_object_height_calibrated, K_CALIBRATED

# ------------------------------------------------------------
# Initialize YOLOv8 model 
# (We load it here, but we pass it to the height module to use)
# ------------------------------------------------------------
yolo_model = YOLO("D:/Capstone/Final/models/yolov8n.pt")

# ------------------------------------------------------------
# Main Analysis Pipeline
# ------------------------------------------------------------
def analyze_image(image_path):
    # 1️⃣ Validate input image
    if not os.path.isfile(image_path):
        print(f"❌ Image not found: {image_path}")
        return

    print(f"Processing: {image_path}...")

    # 2️⃣ Run Height Estimation (The Source of Truth)
    # We pass the 'yolo_model' to this function.
    # This function detects the object, measures it, and returns the details.
    # We do NOT run yolo_model(image_path) separately here.
    height_result = estimate_object_height_calibrated(image_path, yolo_model, K_CALIBRATED)
    
    if not height_result:
        print("❌ No object detected or height estimation failed.")
        return

    # Unpack the result strictly from the height module
    estimated_height_cm, object_label, bbox = height_result

    # 3️⃣ Crop object using the bbox provided by the height module
    # This ensures we crop exactly what was measured (e.g., the Sofa, not the suitcase)
    image = cv2.imread(image_path)
    x1, y1, x2, y2 = bbox
    
    # Safety: Ensure coordinates are within image bounds
    h_img, w_img = image.shape[:2]
    x1, x2 = max(0, x1), min(w_img, x2)
    y1, y2 = max(0, y1), min(h_img, y2)
    
    cropped_obj = image[y1:y2, x1:x2]

    # Check if crop is valid
    if cropped_obj.size == 0:
        print("❌ Error: Cropped object is empty.")
        return

    # Save cropped object temporarily for color analysis
    os.makedirs("temp", exist_ok=True)
    cropped_path = os.path.join("temp", "temp_cropped.jpg")
    cv2.imwrite(cropped_path, cropped_obj)

    # 4️⃣ Identify Color (Using your new module)
    # Returns a single string name (e.g., "brown")
    color_name = get_dominant_color(cropped_path)

    # 5️⃣ Identify Material
    material_name, mat_conf = predict_material(cropped_obj)

    # 6️⃣ Print Final Output
    print("\n--- FINAL ANALYSIS ---")
    print(f"Object:   {object_label}")
    print(f"Material: {material_name} ({mat_conf:.2f})")
    print(f"Color:    {color_name}")
    print(f"Height:   {estimated_height_cm:.2f} cm")

# ------------------------------------------------------------
# Run the integrated system
# ------------------------------------------------------------
if __name__ == "__main__":
    image_path = "images/6.jpg" 
    analyze_image(image_path)