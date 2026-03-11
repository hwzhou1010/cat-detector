import cv2
import numpy as np
import time
import pygame
import random

# --- CONFIGURATION ---
PROTO_PATH = "./MobileNetSSD_deploy.prototxt.txt"
MODEL_PATH = "./MobileNetSSD_deploy.caffemodel"
AUDIO_FILES = ["./hiss.wav","./bang.wav","./vacuum.wav"]

# Detection Settings
CONFIDENCE_THRESHOLD = 0.4  # Lowered because the cat is far away
IOU_THRESHOLD = 0.15         # 15% of cat must be in tree zone
COOLDOWN_SECONDS = 10
MOTION_THRESHOLD = 500       # Sensitivity of motion (lower = more sensitive)

# Coordinates [x1, y1, x2, y2]
TREE_ZONE = [85, 155, 196, 235]

# The "Zoom" area (ROI). We make this larger than the tree to see the cat nearby.
SCAN_ZONE = [50, 100, 250, 280] 

CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
           "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
           "dog", "horse", "motorbike", "person", "pottedplant",
           "sheep", "sofa", "train", "tvmonitor"]

# --- INITIALIZATION ---
pygame.mixer.init()
sounds = []
for f in AUDIO_FILES:
    try:
        sounds.append(pygame.mixer.Sound(f))
    except pygame.error as e:
        print(f"Failed to load {f}: {e}")
net = cv2.dnn.readNetFromCaffe(PROTO_PATH, MODEL_PATH)
vs = cv2.VideoCapture(0)
time.sleep(2.0)

last_trigger_time = 0
avg_frame = None # For motion detection

def calculate_iou(cat_box, tree_box):
    xA = max(cat_box[0], tree_box[0])
    yA = max(cat_box[1], tree_box[1])
    xB = min(cat_box[2], tree_box[2])
    yB = min(cat_box[3], tree_box[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0: return 0
    catArea = (cat_box[2] - cat_box[0]) * (cat_box[3] - cat_box[1])
    return interArea / float(catArea)

def play_alert():
    global last_trigger_time
    current_time = time.time()
    
    if (current_time - last_trigger_time) > COOLDOWN_SECONDS:
        # Pick a random sound from our list
        chosen_sound = random.choice(sounds)
        
        print(f"[ALERT] Cat detected! Playing random sound.")
        chosen_sound.play()
        last_trigger_time = current_time

print("[INFO] Monitoring started...")

try:
    while True:
        ret, frame = vs.read()
        if not ret: break

        frame = cv2.resize(frame, (400, 300))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        # --- STAGE 1: MOTION DETECTION ---
        if avg_frame is None:
            avg_frame = gray.copy().astype("float")
            continue

        cv2.accumulateWeighted(gray, avg_frame, 0.5)
        frame_delta = cv2.absdiff(gray, cv2.convertScaleAbs(avg_frame))
        thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
        
        # Check motion specifically in the SCAN_ZONE
        roi_motion = thresh[SCAN_ZONE[1]:SCAN_ZONE[3], SCAN_ZONE[0]:SCAN_ZONE[2]]
        motion_level = np.sum(roi_motion)

        # --- STAGE 2: ZOOM & AI DETECTION ---
        # Only run AI if enough motion is detected
        if motion_level > MOTION_THRESHOLD:
            # Crop to the SCAN_ZONE (The Zoom)
            roi = frame[SCAN_ZONE[1]:SCAN_ZONE[3], SCAN_ZONE[0]:SCAN_ZONE[2]]
            (rh, rw) = roi.shape[:2]
            
            blob = cv2.dnn.blobFromImage(cv2.resize(roi, (300, 300)), 0.007843, (300, 300), 127.5)
            net.setInput(blob)
            detections = net.forward()

            for i in range(detections.shape[2]):
                confidence = detections[0, 0, i, 2]
                if confidence > CONFIDENCE_THRESHOLD:
                    idx = int(detections[0, 0, i, 1])
                    
                    # Grouping 'dog' as 'cat' because MobileNet often swaps them
                    if CLASSES[idx] in ["cat", "dog"]:
                        # Convert ROI-relative coords back to Global coords
                        box = detections[0, 0, i, 3:7] * np.array([rw, rh, rw, rh])
                        (sX, sY, eX, eY) = box.astype("int")
                        
                        # Global bounding box
                        cat_box = (sX + SCAN_ZONE[0], sY + SCAN_ZONE[1], 
                                   eX + SCAN_ZONE[0], eY + SCAN_ZONE[1])

                        # Check IoU with the Tree
                        overlap = calculate_iou(cat_box, TREE_ZONE)
                        
                        # Draw Cat
                        cv2.rectangle(frame, (cat_box[0], cat_box[1]), (cat_box[2], cat_box[3]), (0, 0, 255), 2)
                        
                        if overlap > IOU_THRESHOLD:
                            cv2.putText(frame, "GET AWAY!", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)
                            play_alert()

        # --- VISUALS ---
        # Draw Tree Zone (Green)
        cv2.rectangle(frame, (TREE_ZONE[0], TREE_ZONE[1]), (TREE_ZONE[2], TREE_ZONE[3]), (0, 255, 0), 1)
        # Draw Scan Zone (Thin Gray - to see the 'zoom' area)
        cv2.rectangle(frame, (SCAN_ZONE[0], SCAN_ZONE[1]), (SCAN_ZONE[2], SCAN_ZONE[3]), (200, 200, 200), 1)
        
        cv2.imshow("Christmas Tree Defender", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"): break

finally:
    vs.release()
    cv2.destroyAllWindows()