import cv2
import numpy as np
import time
import pygame  # Import pygame for audio handling

# --- CONFIGURATION ---
# Files
PROTO_PATH = "./MobileNetSSD_deploy.prototxt.txt"
MODEL_PATH = "./MobileNetSSD_deploy.caffemodel"
AUDIO_FILE = "bell.mp3" # .wav or .mp3

# Detection Settings
CONFIDENCE_THRESHOLD = 0.5  # Sensitivity (0.0 to 1.0)
COOLDOWN_SECONDS = 10       # Seconds to wait before scaring again

# MobileNetSSD Classes
CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
           "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
           "dog", "horse", "motorbike", "person", "pottedplant",
           "sheep", "sofa", "train", "tvmonitor"]

# --- INITIALIZATION ---
print("[INFO] Initializing Audio...")
pygame.mixer.init()
scare_sound = pygame.mixer.Sound(AUDIO_FILE)

print("[INFO] Loading detection model...")
net = cv2.dnn.readNetFromCaffe(PROTO_PATH, MODEL_PATH)

print("[INFO] Starting camera...")
vs = cv2.VideoCapture(0)
time.sleep(2.0) # Warm up camera

last_trigger_time = 0

def play_alert():
    """Plays the audio clip using Pygame."""
    global last_trigger_time
    current_time = time.time()
    
    # Check if we are currently playing or if we are in cooldown
    if (current_time - last_trigger_time) > COOLDOWN_SECONDS:
        print("[ALERT] Cat detected near tree! Playing sound!")
        scare_sound.play()
        last_trigger_time = current_time

def check_intersection(boxA, boxB):
    """
    Checks if two rectangles intersect (Cat Box vs Tree Box).
    """
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interWidth = max(0, xB - xA)
    interHeight = max(0, yB - yA)
    interArea = interWidth * interHeight

    return interArea > 0

def calculate_iou(cat_box, tree_box):
    """
    Calculates how much of the cat is inside the tree zone.
    Returns a value between 0.0 and 1.0
    """
    # Coordinates of the intersection rectangle
    xA = max(cat_box[0], tree_box[0])
    yA = max(cat_box[1], tree_box[1])
    xB = min(cat_box[2], tree_box[2])
    yB = min(cat_box[3], tree_box[3])

    # Compute the area of intersection
    interWidth = max(0, xB - xA)
    interHeight = max(0, yB - yA)
    interArea = interWidth * interHeight

    if interArea == 0:
        return 0.0

    # Area of the cat (Box A)
    catArea = (cat_box[2] - cat_box[0]) * (cat_box[3] - cat_box[1])

    # We divide intersection by cat area to see how much of the cat is "in"
    return interArea / float(catArea)

# --- MAIN LOOP ---
try:
    while True:
        ret, frame = vs.read()
        if not ret:
            break

        # Resize for performance
        frame = cv2.resize(frame, (400, 300))
        (h, w) = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 
                                     0.007843, (300, 300), 127.5)
        net.setInput(blob)
        detections = net.forward()

        cat_box = None
        tree_box = None
        human_box = None

        for i in np.arange(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]

            if confidence > CONFIDENCE_THRESHOLD:
                idx = int(detections[0, 0, i, 1])
                # label = CLASSES[idx]
                label = "{}: {:.2f}%".format(CLASSES[idx],
				confidence * 100)

                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")

                # Change your filtering to include "lookalikes"
                lookalikes = ["cat", "dog", "bird"]
                if any(label.startswith(name) for name in lookalikes):
                    cat_box = (startX, startY, endX, endY)
                # if label.startswith("cat"):
                #     cat_box = (startX, startY, endX, endY)
                    cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 0, 255), 2)
                    cv2.putText(frame, label, (startX, startY - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                # elif label.startswith("dog"):
                #     cat_box = (startX, startY, endX, endY)
                #     cv2.rectangle(frame, (startX, startY), (endX, endY), (255, 0, 0), 2)
                #     cv2.putText(frame, label, (startX, startY - 10),
                #                 cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

                # elif label.startswith("pottedplant"):
                #     tree_box = (startX, startY, endX, endY)
                #     cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)
                #     cv2.putText(frame, label, (startX, startY - 10),
                #                 cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                elif label.startswith("person"):
                    human_box = (startX, startY, endX, endY)
                    cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)
                    cv2.putText(frame, label, (startX, startY - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # --- TRIGGER LOGIC ---
        tree_x1, tree_y1, tree_x2, tree_y2 = 100, 150, 196, 223 
        tree_box = (tree_x1, tree_y1, tree_x2, tree_y2)

        # Draw the zone (Light Green for safe, Red for alert)
        zone_color = (0, 255, 0)

        if cat_box is not None:
            overlap_score = calculate_iou(cat_box, tree_box)
            
            # Threshold: 0.15 means 15% of the cat must be in the zone
            if overlap_score > 0.15:
                zone_color = (0, 0, 255) # Turn zone red
                cv2.putText(frame, f"INTRUDER: {overlap_score:.2f}", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                play_alert()

        # if human_box is not None:
        #     overlap_score = calculate_iou(human_box, tree_box)
            
        #     # Threshold: 0.15 means 15% of the cat must be in the zone
        #     if overlap_score > 0.15:
        #         zone_color = (0, 0, 255) # Turn zone red
        #         cv2.putText(frame, f"INTRUDER: {overlap_score:.2f}", (10, 30), 
        #                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        #         play_alert()

        # Draw the Tree Zone on every frame for visual debugging
        cv2.rectangle(frame, (tree_x1, tree_y1), (tree_x2, tree_y2), zone_color, 2)



        # Display output (Optional)
        cv2.imshow("Cat Detector", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

except KeyboardInterrupt:
    print("[INFO] Stopping...")

finally:
    vs.release()
    cv2.destroyAllWindows()