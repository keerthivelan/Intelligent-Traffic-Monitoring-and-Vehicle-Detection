import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open video
cap = cv2.VideoCapture("traffic.mp4.mp4")

# Get video size
width = int(cap.get(3))
height = int(cap.get(4))

# Save output video
out = cv2.VideoWriter(
    "outputs/result.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'),
    20,
    (width, height)
)

# Create resizable window
cv2.namedWindow("Traffic Monitoring", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Traffic Monitoring", 1200, 700)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Detect objects
    results = model(frame)

    # Draw boxes and labels
    annotated_frame = results[0].plot()

    # Vehicle counters
    cars = 0
    buses = 0
    trucks = 0
    motorcycles = 0

    # Count only vehicle classes
    for box in results[0].boxes:
        cls = int(box.cls[0])

        # YOLO class IDs
        if cls == 2:      # Car
            cars += 1
        elif cls == 5:    # Bus
            buses += 1
        elif cls == 7:    # Truck
            trucks += 1
        elif cls == 3:    # Motorcycle
            motorcycles += 1

    # Total vehicles
    total = cars + buses + trucks + motorcycles

    # Traffic density
    if total < 10:
        density = "Low"
    elif total < 25:
        density = "Medium"
    else:
        density = "High"

    # Display information
    cv2.putText(
        annotated_frame,
        f"Cars: {cars}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Buses: {buses}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Trucks: {trucks}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Motorcycles: {motorcycles}",
        (20, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Total Vehicles: {total}",
        (20, 200),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Traffic: {density}",
        (20, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Save output frame
    out.write(annotated_frame)

    # Show video
    cv2.imshow("Traffic Monitoring", annotated_frame)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
out.release()
cv2.destroyAllWindows()