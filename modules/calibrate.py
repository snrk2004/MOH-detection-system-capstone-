import cv2
import os
from ultralytics import YOLO

# --- 1. SET THESE VALUES ---

# Put your known object's real height in cm
KNOWN_OBJECT_REAL_HEIGHT_CM = 30.0  # e.g., 30.0 for your bottle

# Put the path to your calibration image
IMAGE_TO_CALIBRATE = "D:/Capstone/Final/images/4.jpg" # e.g., your bottle image

# ---

def calculate_k_constant(image_path: str, model: YOLO, known_height: float):
    """
    Loads a calibration image, detects the object, and calculates
    the 'K' constant based on its known real-world height.
    """
    
    # Load Image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image from {image_path}")
        return

    image_height, _ = image.shape[:2]

    # Run Object Detection
    print(f"Processing calibration image: {image_path}...")
    results = model(image)

    # Find the largest object
    main_object_box = None
    max_area = 0

    if results[0].boxes:
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            area = (x2 - x1) * (y2 - y1)
            
            if area > max_area:
                max_area = area
                main_object_box = (int(x1), int(y1), int(x2), int(y2))

    if main_object_box is None:
        print("Error: No objects detected in the calibration image.")
        return

    # Get pixel measurements
    x1, y1, x2, y2 = main_object_box
    
    object_height_pixels = y2 - y1
    reference_pixels = image_height - y2

    # Check for errors
    if reference_pixels <= 0 or object_height_pixels <= 0:
        print("Error: Invalid pixel measurements. Object base may be")
        print("at or below the image bottom, or pixel height is zero.")
        return

    # Calculate K using the rearranged formula:
    # K = (Real_Height * Reference_Pixels) / Pixel_Height
    k_constant = (known_height * reference_pixels) / object_height_pixels

    # Print the results
    print("\n--- CALIBRATION COMPLETE ---")
    print(f"Known Object Height: {known_height} cm")
    print(f"Detected Pixel Height: {object_height_pixels} px")
    print(f"Detected Reference Pixels (base to bottom): {reference_pixels} px")
    print("\n----------------------------------------------------")
    print(f"   Your Calibrated K-Constant is: {k_constant:.4f}")
    print("----------------------------------------------------")
    print("\nCopy this 'K' value and paste it into 'measure.py'.")

    # Optionally display the image for verification
    # cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    # cv2.line(image, ((x1+x2)//2, y2), ((x1+x2)//2, image_height), (0, 0, 255), 2)
    # cv2.imshow("Calibration Image - Press any key to quit", image)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()


# --- Main Execution ---
if __name__ == "__main__":
    
    # Load the YOLOv8 model
    print("Loading YOLOv8 model...")
    try:
        yolo_model = YOLO("D:/Capstone/Final/models/yolov8n.pt")
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading YOLO model: {e}")
        exit()

    # Check if the image file exists
    if not os.path.isfile(IMAGE_TO_CALIBRATE):
        print(f"Error: Calibration image not found at '{IMAGE_TO_CALIBRATE}'")
        print("Please update the 'IMAGE_TO_CALIBRATE' variable.")
    else:
        # Run the calibration
        calculate_k_constant(IMAGE_TO_CALIBRATE, yolo_model, KNOWN_OBJECT_REAL_HEIGHT_CM)