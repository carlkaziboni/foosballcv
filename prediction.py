import cv2
import numpy as np
from ultralytics import YOLO
import time

# Load the trained model
model = YOLO("runs/detect/train3/weights/best.pt")  # Update path to your best weights

# Open webcam (iPhone or default webcam)
# If you have multiple cameras, you may need to try different indices (0, 1, 2, etc.)
cap = cv2.VideoCapture(0)

# Set camera properties for better performance
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    print("Error: Cannot open webcam. Make sure your iPhone is set up as a webcam.")
    exit()

print("Starting real-time detection. Press 'q' to quit.")
print("=" * 60)

frame_count = 0
fps_time = time.time()

try:
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("Error: Failed to capture frame")
            break
        
        # Flip frame horizontally (optional, for mirror effect)
        frame = cv2.flip(frame, 1)
        
        # Run YOLO inference
        results = model(frame, conf=0.3)  # conf threshold of 0.3
        
        # Get the annotated frame with bounding boxes
        annotated_frame = results[0].plot()
        
        # Convert BGR to RGB for display
        annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        
        # Calculate and display FPS
        frame_count += 1
        elapsed_time = time.time() - fps_time
        if elapsed_time > 1:
            fps = frame_count / elapsed_time
            frame_count = 0
            fps_time = time.time()
        else:
            fps = frame_count / elapsed_time
        
        # Add FPS text
        cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Add detection count
        detection_count = len(results[0].boxes)
        cv2.putText(annotated_frame, f"Detections: {detection_count}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Display the frame
        cv2.imshow("Foosball Detection - Real-time", annotated_frame)
        
        # Print detection info to console every 30 frames
        if frame_count % 30 == 0:
            print(f"Frame {frame_count}: {detection_count} detections | FPS: {fps:.1f}")
            for i, box in enumerate(results[0].boxes):
                class_name = results[0].names[int(box.cls[0])]
                confidence = box.conf[0].item()
                print(f"  - {class_name}: {confidence:.2f}")
        
        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nQuitting...")
            break

except KeyboardInterrupt:
    print("\nInterrupted by user")

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Detection stopped.")
