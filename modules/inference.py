# import cv2
# import numpy as np

# # Model files
# prototxt        = "D:/Capstone/Final/categories.txt"
# caffemodel      = "D:/Capstone/Final/minc-googlenet.caffemodel"
# categories_file = "D:/Capstone/Final/minc-googlenet.caffemodel"

# # 🔹 Set your image path here
# image_path = "4.jpg"   # <-- change this to your image file

# # Load categories
# with open(categories_file, "r") as f:
#     categories = [line.strip() for line in f.readlines()]

# # Load model
# net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)

# # Load image
# image = cv2.imread(image_path)
# if image is None:
#     raise FileNotFoundError(f"Image not found: {image_path}")
# # Preprocess for GoogLeNet
# blob = cv2.dnn.blobFromImage(image, 1.0, (224, 224),
#                              (104, 117, 124),
#                              swapRB=False, crop=False)
# net.setInput(blob)
# # Run forward pass
# preds = net.forward()
# class_id = np.argmax(preds)
# confidence = preds[0][class_id]
# # Print result only
# print(f"Predicted Material: {categories[class_id]} (Confidence: {confidence:.4f})")










import cv2
import numpy as np
import os

# Model file paths (relative)
PROTOTXT = "D:/Capstone/Final/models/deploy-googlenet.prototxt"
CAFFEMODEL = "D:/Capstone/Final/models/minc-googlenet.caffemodel"
CATEGORIES_FILE = "D:/Capstone/Final/models/categories.txt"

# Load model and categories only once
with open(CATEGORIES_FILE, "r") as f:
    categories = [line.strip() for line in f.readlines()]

net = cv2.dnn.readNetFromCaffe(PROTOTXT, CAFFEMODEL)

def predict_material(cropped_image):
    """
    Takes a cropped image (numpy array) and returns (material_name, confidence)
    """
    blob = cv2.dnn.blobFromImage(
        cropped_image, 1.0, (224, 224), (104, 117, 124), swapRB=False, crop=False
    )
    net.setInput(blob)
    preds = net.forward()
    class_id = np.argmax(preds)
    confidence = float(preds[0][class_id])
    return categories[class_id], confidence
