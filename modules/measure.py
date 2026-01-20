# import cv2
# import os
# from ultralytics import YOLO

# # --- 1. SET THESE VALUES ---

# # !!! IMPORTANT !!!
# # Paste the 'K' value you got from running 'calibrate.py'
# K_CALIBRATED = 64.3228  # <--- UPDATE THIS VALUE

# # Set the path to the new image you want to measure
# IMAGE_TO_MEASURE = "cropped_chair_0.jpg"

# # ---

# # Directory to save output images
# OUTPUT_DIR = "output"

# # Colors for annotations (B, G, R)
# COLOR_GREEN = (0, 255, 0)
# COLOR_RED = (0, 0, 255)


# def estimate_object_height_calibrated(image_path: str, model: YOLO, k_value: float):
#     """
#     Estimates an object's height using the calibrated 'K' constant
#     and the mentor's perspective-aware model.
#     """
    
#     # 1. --- Load Image ---
#     image = cv2.imread(image_path)
#     if image is None:
#         print(f"Error: Could not load image from {image_path}")
#         return

#     image_height, _ = image.shape[:2]
#     output_image = image.copy()

#     # 2. --- Run Object Detection ---
#     print(f"\nProcessing {image_path}...")
#     results = model(image)

#     # 3. --- Find the Main Object (Largest Bounding Box) ---
#     main_object_box = None
#     main_object_label = ""
#     max_area = 0

#     if results[0].boxes:
#         for box in results[0].boxes:
#             x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
#             area = (x2 - x1) * (y2 - y1)
            
#             if area > max_area:
#                 max_area = area
#                 main_object_box = (int(x1), int(y1), int(x2), int(y2))
#                 cls_id = int(box.cls[0])
#                 main_object_label = model.names[cls_id]

#     if main_object_box is None:
#         print("Error: No objects detected in the image.")
#         return

#     # 4. --- Apply the "Calibrated Mentor's Method" ---
#     x1, y1, x2, y2 = main_object_box
    
#     object_height_pixels = y2 - y1
#     reference_pixels = image_height - y2

#     if reference_pixels <= 0 or object_height_pixels <= 0:
#         print("Error: Invalid pixel measurements. Object base may be")
#         print("at or below the image bottom, or pixel height is zero.")
#         return

#     # The calibrated formula:
#     # Height = Pixel_Height * [ K / Reference_Pixels ]
#     estimated_height_cm = object_height_pixels * (k_value / reference_pixels)

#     # 5. --- Print Calculations to Console ---
#     print("--- Estimation Results (Calibrated Method) ---")
#     print(f"Detected Object: {main_object_label}")
#     print(f"Using K Constant: {k_value:.2f}")
#     print(f"Object Height (Pixels): {object_height_pixels} px")
#     print(f"Reference Distance (Pixels): {reference_pixels} px")
#     print(f"ESTIMATED REAL HEIGHT: {estimated_height_cm:.2f} cm")
#     print("----------------------------------------------")

#     # 6. --- Annotate the Output Image ---
#     cv2.rectangle(output_image, (x1, y1), (x2, y2), COLOR_GREEN, 2)
#     label_text = f"{main_object_label}: {estimated_height_cm:.2f} cm"
#     cv2.putText(output_image, label_text, (x1, y1 - 10), 
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_GREEN, 2)

#     line_x = (x1 + x2) // 2
#     cv2.line(output_image, (line_x, y2), (line_x, image_height), COLOR_RED, 2)
#     ref_text = f"Ref. Pixels: {reference_pixels} px"
#     cv2.putText(output_image, ref_text, (line_x + 10, image_height - 10), 
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_RED, 2)

#     # 7. --- Save and Display ---
#     os.makedirs(OUTPUT_DIR, exist_ok=True)
#     base_filename = os.path.basename(image_path)
#     save_path = os.path.join(OUTPUT_DIR, f"estimated_{base_filename}")
#     cv2.imwrite(save_path, output_image)
#     print(f"Annotated image saved to: {save_path}")

#     cv2.namedWindow("Height Estimation", cv2.WINDOW_NORMAL)
#     cv2.imshow("Height Estimation", output_image)
#     print("\nPress any key to close the image window.")
#     cv2.waitKey(0)
#     cv2.destroyAllWindows()


# # --- Main Execution ---
# if __name__ == "__main__":
    
#     # Load the YOLOv8 model
#     print("Loading YOLOv8 model...")
#     try:
#         yolo_model = YOLO("yolov8n.pt")
#         print("Model loaded successfully.")
#     except Exception as e:
#         print(f"Error loading YOLO model: {e}")
#         exit()

#     # Check if the constant was updated (using my example value)
#     if K_CALIBRATED == 20.71: 
#         print("\n" + "!"*60)
#         print("!!! WARNING: You are using the default 'K_CALIBRATED' value. !!!")
#         print("!!! You MUST run 'calibrate.py' first and update this     !!!")
#         print("!!! constant for accurate results.                        !!!")
#         print("!"*60 + "\n")

#     # Check if the image file exists
#     if not os.path.isfile(IMAGE_TO_MEASURE):
#         print(f"Error: Image file not found at '{IMAGE_TO_MEASURE}'")
#         print("Please update the 'IMAGE_TO_MEASURE' variable.")
#     else:
#         estimate_object_height_calibrated(IMAGE_TO_MEASURE, yolo_model, K_CALIBRATED)





import cv2
import os
from ultralytics import YOLO

# --- Calibrated Constant (update this with your calibration value) ---
K_CALIBRATED = 64.3228  # Example: obtained from calibration script

# --- Output Directory for Annotated Images ---
OUTPUT_DIR = "images/output"

# --- Colors for Annotations (BGR format) ---
COLOR_GREEN = (0, 255, 0)
COLOR_RED = (0, 0, 255)

def estimate_object_height_calibrated(image_path, model, k_value):
    """
    Estimates object height using YOLOv8 detection and calibrated K constant.
    Saves annotated image in 'images/output/' and returns:
    (height_in_cm, object_label, bounding_box)
    """
    image = cv2.imread(image_path)
    if image is None:
        return None

    image_height, _ = image.shape[:2]
    results = model(image)
    main_box = None
    main_label = ""
    max_area = 0

    # --- Find Largest Detected Object ---
    if results[0].boxes:
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            area = (x2 - x1) * (y2 - y1)
            if area > max_area:
                max_area = area
                main_box = (int(x1), int(y1), int(x2), int(y2))
                main_label = model.names[int(box.cls[0])]

    if not main_box:
        return None

    x1, y1, x2, y2 = main_box
    object_height_pixels = y2 - y1
    reference_pixels = image_height - y2

    # --- Safety Checks ---
    if reference_pixels <= 0 or object_height_pixels <= 0:
        return None

    # --- Calibrated Height Formula ---
    estimated_height_cm = object_height_pixels * (k_value / reference_pixels)

    # --- Annotate Output Image ---
    annotated_image = image.copy()
    cv2.rectangle(annotated_image, (x1, y1), (x2, y2), COLOR_GREEN, 2)
    label_text = f"{main_label}: {estimated_height_cm:.2f} cm"
    cv2.putText(annotated_image, label_text, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_GREEN, 2)

    line_x = (x1 + x2) // 2
    cv2.line(annotated_image, (line_x, y2), (line_x, image_height), COLOR_RED, 2)
    ref_text = f"Ref: {reference_pixels}px"
    cv2.putText(annotated_image, ref_text, (line_x + 10, image_height - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_RED, 2)

    # --- Save Annotated Image ---
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    base_filename = os.path.basename(image_path)
    save_path = os.path.join(OUTPUT_DIR, f"estimated_{base_filename}")
    cv2.imwrite(save_path, annotated_image)

    # --- Return Values for Integration ---
    return estimated_height_cm, main_label, main_box
