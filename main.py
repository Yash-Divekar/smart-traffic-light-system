import cv2
import numpy as np
import time
import threading
from ultralytics import YOLO
from IPython.display import clear_output
import matplotlib.pyplot as plt
try:
    import RPi.GPIO as GPIO
except ImportError:
    print("RPi.GPIO not found. Running without GPIO (simulation mode).")
    GPIO = None

# Initialize YOLO model
model = YOLO("yolov8n.pt")  # Replace with your model path if needed

# Define configurations for 4 roads (using pre-recorded videos)
ROADS_CONFIG = {
    "Road1": {
        "detection_area": [(50, 160), (480, 160), (480, 480), (50, 480)],
        "violation_line": [(300, 240), (400, 240)],
        "video_path": "/home/pi/videos/road1.mp4",  # Update to your video path
        "green_pin": 17,  # GPIO pin for green LED
        "red_pin": 18     # GPIO pin for red LED
    },
    "Road2": {
        "detection_area": [(50, 160), (480, 160), (480, 480), (50, 480)],
        "violation_line": [(300, 240), (400, 240)],
        "video_path": "/home/pi/videos/road2.mp4",  # Update to your video path
        "green_pin": 22,
        "red_pin": 23
    },
    "Road3": {
        "detection_area": [(50, 160), (480, 160), (480, 480), (50, 480)],
        "violation_line": [(300, 240), (400, 240)],
        "video_path": "/home/pi/videos/road3.mp4",  # Update to your video path
        "green_pin": 24,
        "red_pin": 25
    },
    "Road4": {
        "detection_area": [(50, 160), (480, 160), (480, 480), (50, 480)],
        "violation_line": [(300, 240), (400, 240)],
        "video_path": "/home/pi/videos/road4.mp4",  # Update to your video path
        "green_pin": 26,
        "red_pin": 27
    }
}

# Global dictionary to store traffic data and signal timings
traffic_data = {road: {"vehicle_count": 0, "violations": 0, "green_time": 0, "red_time": 0, "signal_state": "Red", "last_state": "Red"} for road in ROADS_CONFIG}
data_lock = threading.Lock()  # Lock for thread-safe updates

# Traffic signal timing parameters
MIN_GREEN_TIME = 10  # Minimum green time per pair (seconds)
TOTAL_CYCLE_TIME = 120  # Total cycle time (seconds)

# Define road pairs (opposite roads)
ROAD_PAIRS = [
    ("Road1", "Road3"),  # e.g., North-South
    ("Road2", "Road4")   # e.g., East-West
]

# Initialize GPIO pins for LEDs (if running on Raspberry Pi)
def setup_gpio():
    if GPIO is None:
        print("GPIO setup skipped (simulation mode).")
        return
    GPIO.setmode(GPIO.BCM)
    for road, config in ROADS_CONFIG.items():
        GPIO.setup(config["green_pin"], GPIO.OUT)
        GPIO.setup(config["red_pin"], GPIO.OUT)
        GPIO.output(config["green_pin"], GPIO.LOW)
        GPIO.output(config["red_pin"], GPIO.HIGH)  # Start with red

# Update LED states based on signal state
def update_leds(road, signal_state):
    if GPIO is None:
        return
    green_pin = ROADS_CONFIG[road]["green_pin"]
    red_pin = ROADS_CONFIG[road]["red_pin"]
    if signal_state == "Green":
        GPIO.output(green_pin, GPIO.HIGH)
        GPIO.output(red_pin, GPIO.LOW)
    else:
        GPIO.output(green_pin, GPIO.LOW)
        GPIO.output(red_pin, GPIO.HIGH)

# Function to check if a point is inside a polygon
def point_in_polygon(point, polygon):
    x, y = point
    n = len(polygon)
    inside = False
    p1x, p1y = polygon[0]
    for i in range(n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y) and y <= max(p1y, p2y) and x <= max(p1x, p2x):
            if p1y != p2y:
                xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
            if p1x == p2x or x <= xinters:
                inside = not inside
        p1x, p1y = p2x, p2y
    return inside

# Function to check if a bounding box intersects a line
def intersects_line(box, line):
    x1, y1, x2, y2 = box
    lx1, ly1, lx2, ly2 = line[0][0], line[0][1], line[1][0], line[1][1]
    box_center_x = (x1 + x2) / 2
    box_center_y = (y1 + y2) / 2
    return (min(lx1, lx2) <= box_center_x <= max(lx1, lx2) and
            min(ly1, ly2) <= box_center_y <= max(ly1, ly2))

# Calculate signal timings based on vehicle density for road pairs
def calculate_signal_timings():
    with data_lock:
        # Calculate total vehicle count for each pair
        pair_vehicle_counts = []
        for pair in ROAD_PAIRS:
            total_vehicles = sum(traffic_data[road]["vehicle_count"] for road in pair)
            pair_vehicle_counts.append(total_vehicles)

        total_vehicles = sum(pair_vehicle_counts)
        if total_vehicles == 0:
            total_vehicles = 1  # Avoid division by zero

        # Allocate green time proportionally, ensuring minimum green time
        available_green_time = TOTAL_CYCLE_TIME - (MIN_GREEN_TIME * len(ROAD_PAIRS))
        if available_green_time < 0:
            available_green_time = 0

        pair_green_times = []
        for pair_count in pair_vehicle_counts:
            density_ratio = pair_count / total_vehicles if total_vehicles > 0 else 0.5
            green_time = MIN_GREEN_TIME + (available_green_time * density_ratio)
            pair_green_times.append(round(green_time, 2))

        # Assign green/red times and signal states
        current_time = time.time() % TOTAL_CYCLE_TIME
        pair1_green_duration = pair_green_times[0]
        pair2_green_start = pair1_green_duration
        pair2_green_duration = pair_green_times[1]

        for i, pair in enumerate(ROAD_PAIRS):
            green_time = pair_green_times[i]
            red_time = TOTAL_CYCLE_TIME - green_time
            # Determine signal state based on current time in cycle
            if i == 0:  # Pair 1 (Road1, Road3)
                is_green = 0 <= current_time < pair1_green_duration
            else:  # Pair 2 (Road2, Road4)
                is_green = pair2_green_start <= current_time < pair2_green_start + pair2_green_duration

            signal_state = "Green" if is_green else "Red"
            for road in pair:
                traffic_data[road]["green_time"] = green_time
                traffic_data[road]["red_time"] = red_time
                # Log state changes
                if traffic_data[road]["signal_state"] != signal_state:
                    print(f"{road} signal changed to {signal_state} at {time.time() - start_time:.2f}s")
                    traffic_data[road]["last_state"] = traffic_data[road]["signal_state"]
                    traffic_data[road]["signal_state"] = signal_state
                    update_leds(road, signal_state)

        print("\nTraffic Signal Timings:")
        for road, data in traffic_data.items():
            print(f"{road}: Green = {data['green_time']}s, Red = {data['red_time']}s, Signal = {data['signal_state']}")

# Process video feed for a single road
def process_road(road_name, config, frames, lock, duration=120):
    try:
        cap = cv2.VideoCapture(config["video_path"])
        if not cap.isOpened():
            print(f"Error: Could not open video for {road_name}")
            return

        detection_area = np.array(config["detection_area"], np.int32)
        violation_line = config["violation_line"]
        start_time = time.time()
        last_update_time = start_time

        while cap.isOpened() and (time.time() - start_time) < duration:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Loop video
                continue

            frame = cv2.resize(frame, (640, 480))
            results = model(frame, conf=0.5)

            vehicle_count = 0
            violations = 0
            for result in results:
                boxes = result.boxes.xyxy.cpu().numpy()
                labels = result.boxes.cls.cpu().numpy()
                for box, label in zip(boxes, labels):
                    if model.names[int(label)] in ["car", "truck", "bus", "motorcycle"]:
                        x1, y1, x2, y2 = map(int, box)
                        center = ((x1 + x2) // 2, (y1 + y2) // 2)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)  # Blue for all detected vehicles
                        if point_in_polygon(center, detection_area):
                            vehicle_count += 1
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Green for vehicles in detection area
                            if intersects_line([x1, y1, x2, y2], violation_line):
                                violations += 1
                                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)  # Red for violations

            with lock:
                traffic_data[road_name]["vehicle_count"] = vehicle_count
                traffic_data[road_name]["violations"] = violations

            # Draw detection area and violation line
            cv2.polylines(frame, [detection_area], True, (255, 0, 0), 2)
            cv2.line(frame, violation_line[0], violation_line[1], (0, 255, 255), 2)

            # Add text overlays
            cv2.putText(frame, f"{road_name} - Vehicles: {vehicle_count}, Violations: {violations}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Signal: {traffic_data[road_name]['signal_state']}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0) if traffic_data[road_name]['signal_state'] == "Green" else (0, 0, 255), 2)
            cv2.putText(frame, f"Green: {traffic_data[road_name]['green_time']}s, Red: {traffic_data[road_name]['red_time']}s",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Convert BGR to RGB for Matplotlib
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            with lock:
                frames[road_name].append(frame_rgb)

            # Update signal timings every 10 seconds
            current_time = time.time()
            if current_time - last_update_time >= 10:
                with lock:
                    calculate_signal_timings()
                last_update_time = current_time

        cap.release()
    except Exception as e:
        print(f"Error processing {road_name}: {e}")
        if 'cap' in locals() and cap.isOpened():
            cap.release()

# Main function to process all roads
def main(duration=120):
    global start_time
    start_time = time.time()
    frames = {road: [] for road in ROADS_CONFIG}
    lock = threading.Lock()

    # Initialize GPIO
    setup_gpio()

    # Initialize signal timings
    calculate_signal_timings()

    # Start processing threads for each road
    threads = []
    for road_name, config in ROADS_CONFIG.items():
        thread = threading.Thread(target=process_road, args=(road_name, config, frames, lock, duration))
        threads.append(thread)
        thread.start()

    # Display frames and timings
    try:
        while any(t.is_alive() for t in threads) and (time.time() - start_time) < duration + 5:
            plt.figure(figsize=(15, 8))

            # Display frames in 2x2 grid
            for j, road in enumerate(ROADS_CONFIG.keys()):
                plt.subplot(2, 3, j+1)
                with lock:
                    if frames[road]:
                        plt.imshow(frames[road][-1])  # Show latest frame
                        plt.title(f"{road} - Signal: {traffic_data[road]['signal_state']}",
                                  color='green' if traffic_data[road]['signal_state'] == "Green" else 'red')
                    else:
                        plt.text(0.5, 0.5, f"No frames for {road}", ha='center', va='center')
                    plt.axis('off')

            # Display signal timings
            plt.subplot(2, 3, (5, 6))
            timing_text = "Traffic Signal Timings:\n"
            with lock:
                for road, data in traffic_data.items():
                    timing_text += (f"{road}: {data['signal_state'].capitalize()}, "
                                  f"Green = {data['green_time']}s, "
                                  f"Red = {data['red_time']}s, "
                                  f"Vehicles = {data['vehicle_count']}\n")
            plt.text(0.1, 0.9, timing_text, fontsize=10, va='top')
            plt.axis('off')

            plt.tight_layout()
            plt.show()
            clear_output(wait=True)
            time.sleep(0.1)  # Control display speed

        # Wait for threads to complete
        for t in threads:
            t.join()

    except Exception as e:
        print(f"Error displaying frames: {e}")

    # Clean up GPIO
    if GPIO is not None:
        GPIO.cleanup()

    # Print final traffic data
    print("\nFinal Traffic Data and Timings:")
    for road, data in traffic_data.items():
        print(f"{road}: {data['vehicle_count']} vehicles, {data['violations']} violations, "
              f"Green = {data['green_time']}s, Red = {data['red_time']}s, Signal = {data['signal_state']}")

if __name__ == "__main__":
    main(duration=120)
