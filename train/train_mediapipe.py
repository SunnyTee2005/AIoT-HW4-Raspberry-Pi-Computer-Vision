import os
import cv2
import numpy as np
import joblib
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_ASSET = os.path.join(BASE_DIR, 'hand_landmarker.task')

def make_detector():
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_ASSET),
        num_hands=1,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
        running_mode=mp_vision.RunningMode.IMAGE,
    )
    return mp_vision.HandLandmarker.create_from_options(options)

def extract_landmarks(image_path, detector):
    img = cv2.imread(image_path)
    if img is None:
        return None
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = detector.detect(mp_image)
    if result.hand_landmarks:
        lm = result.hand_landmarks[0]
        coords = np.array([[p.x, p.y, p.z] for p in lm]).flatten()
        return coords
    return None

def load_dataset(folder_path, detector):
    images, labels = [], []
    label_map = {'rock': 0, 'paper': 1, 'scissors': 2}

    for category, label_idx in label_map.items():
        category_path = os.path.join(folder_path, category)
        if not os.path.exists(category_path):
            print(f"⚠️ 找不到 {category} 資料夾: {category_path}")
            continue

        print(f"📂 載入 {category}...")
        ok, skip = 0, 0
        for filename in os.listdir(category_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                path = os.path.join(category_path, filename)
                feat = extract_landmarks(path, detector)
                if feat is not None:
                    images.append(feat)
                    labels.append(label_idx)
                    ok += 1
                else:
                    skip += 1
        print(f"   ✅ {ok} 張成功, ⚠️ {skip} 張偵測不到手")

    return np.array(images), np.array(labels)

def main():
    train_dir = os.path.join(BASE_DIR, 'dataset', 'train')
    test_dir  = os.path.join(BASE_DIR, 'dataset', 'test')
    demo_dir  = os.path.join(BASE_DIR, 'demo')

    detector = make_detector()

    print("=== 步驟 1: 讀取訓練集 ===")
    X_train, y_train = load_dataset(train_dir, detector)
    print(f"訓練樣本: {len(X_train)}\n")

    print("=== 步驟 2: 讀取測試集 ===")
    X_test, y_test = load_dataset(test_dir, detector)
    print(f"測試樣本: {len(X_test)}\n")

    detector.close()

    if len(X_train) == 0:
        print("❌ 沒有讀取到任何訓練資料")
        return

    print("=== 步驟 3: 訓練 SVM ===")
    clf = SVC(kernel='rbf', C=10, gamma='scale', probability=True)
    clf.fit(X_train, y_train)

    print("=== 步驟 4: 評估 ===")
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"🎯 準確率: {acc * 100:.2f}%\n")
    print(classification_report(y_test, y_pred, target_names=['Rock', 'Paper', 'Scissors']))

    os.makedirs(demo_dir, exist_ok=True)
    model_path = os.path.join(demo_dir, 'rps_mediapipe_model.pkl')
    joblib.dump(clf, model_path)
    print(f"✅ 模型儲存至: {model_path}")

if __name__ == "__main__":
    main()
