# # -*- coding: utf-8 -*-
# """
# Driver Drowsiness Detection – Real-Time (Webcam)
# FINAL VERSION
# - Square head box
# - Dual-eye CNN inference
# - Separate eye colors
# - Blink counting
# - Debounced eye closure
# - Hysteresis thresholds
# - Wall-clock timing
# """

# # --------------------------------------------------
# # IMPORTS
# # --------------------------------------------------
# import cv2
# import numpy as np
# import os
# import time
# import threading
# import winsound

# from tensorflow.keras.models import load_model
# from tensorflow.keras.preprocessing.image import img_to_array
# from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# # --------------------------------------------------
# # PATHS
# # --------------------------------------------------
# BASE_DIR = r"D:\OneDrive - JK Paper Limited\Personal\AI Course\Deep Learning\Driver Drowsiness Detection"
# MODEL_PATH = os.path.join(BASE_DIR, "driver_drowsiness_classifier.h5")

# IMG_SIZE = 224
# CLASS_NAMES = ["Close-Eyes", "Open-Eyes"]

# # --------------------------------------------------
# # SEMANTIC PARAMETERS
# # --------------------------------------------------
# CLOSE_THRESHOLD = 0.45
# OPEN_THRESHOLD = 0.60

# DEBOUNCE_CLOSED_FRAMES = 5
# MAX_MISSING_EYE_FRAMES = 3

# DROWSY_SECONDS = 2.5
# MAX_BLINK_DURATION = 0.4   # seconds (blink upper bound)

# # --------------------------------------------------
# # ALARM
# # --------------------------------------------------
# ALARM_FREQ = 2000
# ALARM_DURATION = 800

# alarm_active = False
# alarm_stop_event = threading.Event()
# alarm_thread = None

# def alarm_loop():
#     while not alarm_stop_event.is_set():
#         winsound.Beep(ALARM_FREQ, ALARM_DURATION)
#         time.sleep(0.2)

# def start_alarm():
#     global alarm_active, alarm_thread
#     if not alarm_active:
#         alarm_active = True
#         alarm_stop_event.clear()
#         alarm_thread = threading.Thread(target=alarm_loop, daemon=True)
#         alarm_thread.start()

# def stop_alarm():
#     global alarm_active
#     if alarm_active:
#         alarm_stop_event.set()
#         if alarm_thread and alarm_thread.is_alive():
#             alarm_thread.join(timeout=1)
#         alarm_active = False
#         alarm_stop_event.clear()

# # --------------------------------------------------
# # LOAD MODEL & CASCADES
# # --------------------------------------------------
# print("[INFO] Loading model...")
# model = load_model(MODEL_PATH)
# print("[INFO] Model loaded")

# face_cascade = cv2.CascadeClassifier(
#     cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
# )
# eye_cascade = cv2.CascadeClassifier(
#     cv2.data.haarcascades + "haarcascade_eye.xml"
# )

# # --------------------------------------------------
# # VIDEO
# # --------------------------------------------------
# cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
# time.sleep(2)

# # --------------------------------------------------
# # STATE VARIABLES
# # --------------------------------------------------
# closed_frame_count = 0
# missing_eye_frames = 0
# eyes_closed_start_time = None
# prev_eye_state = "Open"

# blink_count = 0
# blink_start_time = None

# prev_time = 0

# # --------------------------------------------------
# # MAIN LOOP
# # --------------------------------------------------
# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     faces = face_cascade.detectMultiScale(gray, 1.3, 5)

#     state_text = "No Face"
#     color = (200, 200, 200)

#     for (x, y, w, h) in faces:
#         # -------- Square head box --------
#         size = max(w, h)
#         cx, cy = x + w // 2, y + h // 2

#         x1 = max(0, cx - size // 2)
#         y1 = max(0, cy - size // 2)
#         x2 = min(frame.shape[1], x1 + size)
#         y2 = min(frame.shape[0], y1 + size)

#         face_gray = gray[y1:y2, x1:x2]
#         face_color = frame[y1:y2, x1:x2]

#         cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)

#         eyes = eye_cascade.detectMultiScale(face_gray, 1.1, 3)

#         # -------- Missing-eye tolerance --------
#         if len(eyes) == 0:
#             missing_eye_frames += 1
#         else:
#             missing_eye_frames = 0

#         eye_visible = missing_eye_frames <= MAX_MISSING_EYE_FRAMES
#         open_probs = []

#         if eye_visible and len(eyes) > 0:
#             for idx, (ex, ey, ew, eh) in enumerate(eyes[:2]):
#                 eye_roi = face_color[ey:ey + eh, ex:ex + ew]

#                 # Left / Right eye colors
#                 eye_color = (255, 0, 0) if idx == 0 else (0, 165, 255)

#                 cv2.rectangle(
#                     frame,
#                     (x1 + ex, y1 + ey),
#                     (x1 + ex + ew, y1 + ey + eh),
#                     eye_color, 2
#                 )

#                 eye_img = cv2.resize(eye_roi, (IMG_SIZE, IMG_SIZE))
#                 eye_img = cv2.cvtColor(eye_img, cv2.COLOR_BGR2RGB)
#                 eye_img = img_to_array(eye_img)
#                 eye_img = preprocess_input(eye_img)
#                 eye_img = np.expand_dims(eye_img, axis=0)

#                 preds = model.predict(eye_img, verbose=0)[0]
#                 open_probs.append(preds[CLASS_NAMES.index("Open-Eyes")])

#             open_prob = np.mean(open_probs)
#         else:
#             open_prob = 0.0

#         # -------- Hysteresis --------
#         if open_prob < CLOSE_THRESHOLD:
#             is_eye_closed = True
#         elif open_prob > OPEN_THRESHOLD:
#             is_eye_closed = False
#         else:
#             is_eye_closed = prev_eye_state == "Closed"

#         current_time = time.time()

#         # -------- Blink detection --------
#         if is_eye_closed and prev_eye_state == "Open":
#             blink_start_time = current_time

#         if not is_eye_closed and prev_eye_state == "Closed":
#             if blink_start_time:
#                 duration = current_time - blink_start_time
#                 if duration <= MAX_BLINK_DURATION:
#                     blink_count += 1
#             blink_start_time = None

#         # -------- Drowsiness logic --------
#         if is_eye_closed:
#             closed_frame_count += 1
#             state_text = "Eyes Closed"
#             color = (0, 0, 255)

#             if closed_frame_count >= DEBOUNCE_CLOSED_FRAMES:
#                 if eyes_closed_start_time is None:
#                     eyes_closed_start_time = current_time

#                 if (current_time - eyes_closed_start_time) >= DROWSY_SECONDS:
#                     state_text = "DROWSY!"
#                     start_alarm()
#         else:
#             state_text = "Eyes Open"
#             color = (0, 255, 0)

#             stop_alarm()
#             closed_frame_count = 0
#             eyes_closed_start_time = None

#         prev_eye_state = "Closed" if is_eye_closed else "Open"
#         break

#     # -------- FPS --------
#     curr_time = time.time()
#     fps = int(1 / (curr_time - prev_time)) if prev_time else 0
#     prev_time = curr_time

#     # -------- DISPLAY --------
#     cv2.rectangle(frame, (10, 10), (420, 150), color, -1)

#     cv2.putText(frame, f"State: {state_text}", (20, 45),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

#     cv2.putText(frame, f"Blinks: {blink_count}", (20, 80),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

#     cv2.putText(frame, f"FPS: {fps}", (20, 115),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

#     cv2.imshow("Driver Drowsiness Detection", frame)

#     if cv2.waitKey(1) & 0xFF == ord("q"):
#         break

# # --------------------------------------------------
# # CLEANUP
# # --------------------------------------------------
# stop_alarm()
# cap.release()
# cv2.destroyAllWindows()


# -*- coding: utf-8 -*-
"""
Driver Drowsiness Detection – Real-Time (Webcam)
FINAL PROFESSIONAL VERSION
- CNN for drowsiness
- EAR for blink counting (correct)
- Square face box
- Dual-eye inference
- Separate eye colors
"""

# --------------------------------------------------
# IMPORTS
# --------------------------------------------------
import cv2
import numpy as np
import os
import time
import threading
import winsound

import mediapipe as mp
from scipy.spatial import distance as dist

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --------------------------------------------------
# PATHS
# --------------------------------------------------
BASE_DIR = r"D:\OneDrive - JK Paper Limited\Personal\AI Course\Deep Learning\Driver Drowsiness Detection"
MODEL_PATH = os.path.join(BASE_DIR, "driver_drowsiness_classifier.h5")

IMG_SIZE = 224
CLASS_NAMES = ["Close-Eyes", "Open-Eyes"]

# --------------------------------------------------
# PARAMETERS
# --------------------------------------------------
CLOSE_THRESHOLD = 0.45
OPEN_THRESHOLD = 0.60

DEBOUNCE_CLOSED_FRAMES = 5
MAX_MISSING_EYE_FRAMES = 3
DROWSY_SECONDS = 2.5

# ---- Blink (EAR) ----
EAR_THRESHOLD = 0.23
EAR_CONSEC_FRAMES = 2

# --------------------------------------------------
# ALARM
# --------------------------------------------------
ALARM_FREQ = 2000
ALARM_DURATION = 800

alarm_active = False
alarm_stop_event = threading.Event()
alarm_thread = None

def alarm_loop():
    while not alarm_stop_event.is_set():
        winsound.Beep(ALARM_FREQ, ALARM_DURATION)
        time.sleep(0.2)

def start_alarm():
    global alarm_active, alarm_thread
    if not alarm_active:
        alarm_active = True
        alarm_stop_event.clear()
        alarm_thread = threading.Thread(target=alarm_loop, daemon=True)
        alarm_thread.start()

def stop_alarm():
    global alarm_active
    if alarm_active:
        alarm_stop_event.set()
        if alarm_thread and alarm_thread.is_alive():
            alarm_thread.join(timeout=1)
        alarm_active = False
        alarm_stop_event.clear()

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------
print("[INFO] Loading model...")
model = load_model(MODEL_PATH)
print("[INFO] Model loaded")

# --------------------------------------------------
# CASCADES & MEDIAPIPE
# --------------------------------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# --------------------------------------------------
# VIDEO
# --------------------------------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
time.sleep(2)

# --------------------------------------------------
# STATE VARIABLES
# --------------------------------------------------
closed_frame_count = 0
missing_eye_frames = 0
eyes_closed_start_time = None
prev_eye_state = "Open"

blink_count = 0
ear_frame_counter = 0

prev_time = 0

# --------------------------------------------------
# MAIN LOOP
# --------------------------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # ===================== BLINK (EAR) =====================
    mesh_results = face_mesh.process(rgb)
    if mesh_results.multi_face_landmarks:
        landmarks = mesh_results.multi_face_landmarks[0].landmark
        h, w, _ = frame.shape

        left_eye = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in LEFT_EYE]
        right_eye = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in RIGHT_EYE]

        left_ear = eye_aspect_ratio(left_eye)
        right_ear = eye_aspect_ratio(right_eye)
        ear = (left_ear + right_ear) / 2.0

        if ear < EAR_THRESHOLD:
            ear_frame_counter += 1
        else:
            if ear_frame_counter >= EAR_CONSEC_FRAMES:
                blink_count += 1
            ear_frame_counter = 0

    # ===================== DROWSINESS (CNN) =====================
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    state_text = "No Face"
    color = (200, 200, 200)

    for (x, y, w, h) in faces:
        size = max(w, h)
        cx, cy = x + w // 2, y + h // 2
        x1, y1 = max(0, cx - size // 2), max(0, cy - size // 2)
        x2, y2 = min(frame.shape[1], x1 + size), min(frame.shape[0], y1 + size)

        face_gray = gray[y1:y2, x1:x2]
        face_color = frame[y1:y2, x1:x2]

        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)

        eyes = eye_cascade.detectMultiScale(face_gray, 1.1, 3)

        if len(eyes) == 0:
            missing_eye_frames += 1
        else:
            missing_eye_frames = 0

        open_probs = []

        if missing_eye_frames <= MAX_MISSING_EYE_FRAMES:
            for idx, (ex, ey, ew, eh) in enumerate(eyes[:2]):
                eye_roi = face_color[ey:ey + eh, ex:ex + ew]
                eye_color = (255, 0, 0) if idx == 0 else (0, 165, 255)

                cv2.rectangle(frame, (x1 + ex, y1 + ey),
                              (x1 + ex + ew, y1 + ey + eh), eye_color, 2)

                eye_img = cv2.resize(eye_roi, (IMG_SIZE, IMG_SIZE))
                eye_img = cv2.cvtColor(eye_img, cv2.COLOR_BGR2RGB)
                eye_img = img_to_array(eye_img)
                eye_img = preprocess_input(eye_img)
                eye_img = np.expand_dims(eye_img, axis=0)

                preds = model.predict(eye_img, verbose=0)[0]
                open_probs.append(preds[CLASS_NAMES.index("Open-Eyes")])

            open_prob = np.mean(open_probs)
        else:
            open_prob = 0.0

        if open_prob < CLOSE_THRESHOLD:
            is_eye_closed = True
        elif open_prob > OPEN_THRESHOLD:
            is_eye_closed = False
        else:
            is_eye_closed = prev_eye_state == "Closed"

        now = time.time()

        if is_eye_closed:
            closed_frame_count += 1
            state_text = "Eyes Closed"
            color = (0, 0, 255)

            if closed_frame_count >= DEBOUNCE_CLOSED_FRAMES:
                if eyes_closed_start_time is None:
                    eyes_closed_start_time = now
                if now - eyes_closed_start_time >= DROWSY_SECONDS:
                    state_text = "DROWSY!"
                    start_alarm()
        else:
            stop_alarm()
            closed_frame_count = 0
            eyes_closed_start_time = None
            state_text = "Eyes Open"
            color = (0, 255, 0)

        prev_eye_state = "Closed" if is_eye_closed else "Open"
        break

    # ===================== DISPLAY =====================
    curr_time = time.time()
    fps = int(1 / (curr_time - prev_time)) if prev_time else 0
    prev_time = curr_time

    cv2.rectangle(frame, (10, 10), (430, 160), color, -1)

    cv2.putText(frame, f"State: {state_text}", (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

    cv2.putText(frame, f"Blinks: {blink_count}", (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2)

    cv2.putText(frame, f"FPS: {fps}", (20, 125),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# --------------------------------------------------
# CLEANUP
# --------------------------------------------------
stop_alarm()
cap.release()
cv2.destroyAllWindows()
