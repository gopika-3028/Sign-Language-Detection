from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # Load pre-trained YOLOv8 model
model.train(data="C:\Users\Gopika\OneDrive\ドキュメント\project\pro\coco\data.yaml", epochs=50, imgsz=640)
