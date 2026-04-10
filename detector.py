import cv2
import numpy as np
import torch
import warnings
import sys
import os
from pdf2image import convert_from_path
from transformers import AutoImageProcessor, AutoModelForObjectDetection

warnings.simplefilter("ignore")


# ===================== SIGNATURE DETECTION =====================

def detect_signatures_first_page(input_path, LOCAL_MODEL_PATH, THRESHOLD,STORAGE_FOLDER):
    """
    Detect signatures on the first page of PDF or image.
    
    Args:
        input_path: Path to the input PDF or image file
    
    Returns:
        True if 2 or more signatures detected, False otherwise
    """
    
    # Check if file exists
    if not os.path.exists(input_path):
        print(f"Error: File not found: {input_path}")
        return False
    
    # Load model
    processor = AutoImageProcessor.from_pretrained(LOCAL_MODEL_PATH, use_fast=False)
    model = AutoModelForObjectDetection.from_pretrained(LOCAL_MODEL_PATH)
    model.eval()

    # Load first page - use case-insensitive check
    file_ext = os.path.splitext(input_path)[1].lower()
    
    if file_ext == ".pdf":
        images = convert_from_path(input_path, first_page=1, last_page=1)
        image_cv = cv2.cvtColor(np.array(images[0]), cv2.COLOR_RGB2BGR)
    elif file_ext in [".jpg", ".jpeg", ".png"]:
        image_cv = cv2.imread(input_path)
    else:
        print(f"Unsupported file format: {file_ext}")
        return False

    # Detect signatures
    image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
    inputs = processor(images=image_rgb, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    target_sizes = torch.tensor([image_rgb.shape[:2]])
    results = processor.post_process_object_detection(
        outputs, target_sizes=target_sizes, threshold=THRESHOLD
    )[0]

    # Count signatures
    signature_count = 0
    signature_count = 0

    # Draw boxes + count
    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        if int(label) == 0 and score > THRESHOLD:
            signature_count += 1

            x_min, y_min, x_max, y_max = map(int, box.tolist())

            # Draw rectangle
            cv2.rectangle(image_cv, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

            # Add confidence score
            cv2.putText(
                image_cv,
                f"{score:.2f}",
                (x_min, y_min - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

    # ===================== SAVE IMAGE =====================
    file_name = os.path.splitext(os.path.basename(input_path))[0]

    output_path = os.path.join(STORAGE_FOLDER, f"{file_name}_detected.jpg")

    cv2.imwrite(output_path, image_cv)

    print(f"Output saved at: {output_path}")

    # Return True if 2 or more signatures found
    return signature_count >= 1


# ===================== RUN SCRIPT =====================

if __name__ == "__main__":

    input_path = sys.argv[1]
    LOCAL_MODEL_PATH = sys.argv[2]
    THRESHOLD = sys.argv[3]
    STORAGE_FOLDER = sys.argv[4]
    result = detect_signatures_first_page(input_path,LOCAL_MODEL_PATH, float(THRESHOLD),STORAGE_FOLDER)
    print(result)

    # python "C:\Users\admin\Desktop\renuka signature detection\detector\detector.py" "C:\Users\admin\Desktop\renuka signature detection\data_files\76597_DEC25717_CONN00095428_December_2025.pdf" "C:\Users\admin\Desktop\renuka signature detection\detector" "0.4"


