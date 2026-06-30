from ultralytics import YOLO
import cv2
import pygame
import time
import os

pygame.mixer.init()

BIRD_SOUND = r"C:\Users\kohei\OneDrive\デスクトップ\カラス\ショットガン発射.mp3"
BEAR_SOUND = r"C:\Users\kohei\OneDrive\デスクトップ\カラス\オオカミの遠吠え.mp3"

def play_sound(path, volume):
    pygame.mixer.music.load(path)
    pygame.mixer.music.set_volume(volume)
    pygame.mixer.music.play()

model = YOLO("yolov8n.pt")

BIRD_CLASSES = {"bird"}
BEAR_CLASSES = {"bear"}

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise RuntimeError("Camera open failed")

ret, frame = cap.read()
if not ret:
    raise RuntimeError("First frame failed")

last_play_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        cap.release()
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        time.sleep(1)
        continue

    results = model(frame, conf=0.25, verbose=False)

    detected_bird = False
    detected_bear = False

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        cls_name = results[0].names[cls_id]
        if cls_name in BIRD_CLASSES:
            detected_bird = True
        if cls_name in BEAR_CLASSES:
            detected_bear = True

    now = time.time()
    if now - last_play_time >= 1:
        if detected_bear:
            play_sound(BEAR_SOUND, 1.0)
            last_play_time = now
        elif detected_bird:
            play_sound(BIRD_SOUND, 0.6)
            last_play_time = now

    annotated = results[0].plot()
    cv2.imshow("YOLO Camera", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
pygame.quit()
