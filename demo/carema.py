import cv2
import numpy as np
import joblib
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_ASSET = os.path.join(BASE_DIR, 'hand_landmarker.task')
clf_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rps_mediapipe_model.pkl')

if not os.path.exists(clf_path):
    print(f"❌ 找不到模型: {clf_path}")
    print("請先執行 train/train_mediapipe.py 訓練模型")
    exit(1)

clf = joblib.load(clf_path)
LABELS = {0: 'Rock ✊', 1: 'Paper ✋', 2: 'Scissors ✌️'}
COLORS = {0: (60, 60, 220), 1: (60, 200, 60), 2: (220, 60, 60)}

options = mp_vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_ASSET),
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    running_mode=mp_vision.RunningMode.VIDEO,
)

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17),
]

cap = cv2.VideoCapture(0)
frame_idx = 0

with mp_vision.HandLandmarker.create_from_options(options) as detector:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect_for_video(mp_image, frame_idx)
        frame_idx += 1

        label_text = "No hand detected"
        color = (150, 150, 150)

        if result.hand_landmarks:
            lm = result.hand_landmarks[0]
            # 畫關節點
            h, w = frame.shape[:2]
            for conn in HAND_CONNECTIONS:
                p1 = lm[conn[0]]
                p2 = lm[conn[1]]
                cv2.line(frame, (int(p1.x*w), int(p1.y*h)), (int(p2.x*w), int(p2.y*h)), (200, 200, 200), 2)
            for p in lm:
                cv2.circle(frame, (int(p.x*w), int(p.y*h)), 5, (255, 255, 0), -1)

            coords = np.array([[p.x, p.y, p.z] for p in lm]).flatten().reshape(1, -1)
            pred = clf.predict(coords)[0]
            prob = clf.predict_proba(coords)[0][pred]
            label_text = f"{LABELS[pred]}  {prob*100:.1f}%"
            color = COLORS[pred]

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 55), (30, 30, 30), -1)
        cv2.putText(frame, label_text, (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2)

        cv2.imshow("RPS Demo - press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
