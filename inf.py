import cv2
import torch
from ultralytics import YOLO

# Load trained YOLOv8 model (update with your model path)
model = YOLO("best.pt")  # Change 'best.pt' to your trained model

# Check if CUDA is available
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model.to(device)

# Load image (Update with your image path)
image_path = "image-1.jpg"  # Change this to your image file
image = cv2.imread(image_path)

# Run YOLO inference
results = model(image)

# Draw bounding boxes and labels on the image
for result in results:
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])  # Bounding box
        conf = float(box.conf[0])  # Confidence score
        cls = int(box.cls[0])  # Class ID

        # Define label text
        label = f"{model.names[cls]} ({conf:.2f})"

        # Draw bounding box and label on the image
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.5, (0, 255, 0), 2)

# Save the result image
output_path = "output.jpg"
cv2.imwrite(output_path, image)
print(f"Detection result saved as {output_path}")
