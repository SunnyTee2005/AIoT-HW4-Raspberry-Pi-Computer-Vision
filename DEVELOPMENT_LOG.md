# Development Log — 剪刀石頭布手勢辨識專案

---

## 一、專案目標

用攝影機即時辨識「剪刀 ✌️、石頭 ✊、布 ✋」三種手勢，並在 Raspberry Pi 4 上執行。
老師要求：攝影機辨識準確率達到 68% 以上。

---

## 二、專案資料夾結構

```
RSP_demo/
│
├── dataset/                  # 訓練用的手勢圖片資料集
│   ├── train/                # 訓練集（用來讓模型學習）
│   │   ├── rock/             # 石頭圖片（約 840 張）
│   │   ├── paper/            # 布圖片（約 840 張）
│   │   └── scissors/         # 剪刀圖片（約 840 張）
│   ├── test/                 # 測試集（用來評估模型表現，各 124 張）
│   └── validation/           # 驗證集
│
├── train/                    # 訓練腳本
│   ├── train_svm.py          # 原版訓練腳本（老師提供，用像素特徵）
│   ├── train_mediapipe.py    # 新版訓練腳本（我們寫的，用關節點特徵）
│   └── requirements.txt
│
├── demo/                     # 執行展示用的腳本
│   ├── carema.py             # 攝影機即時辨識（我們改寫的）
│   ├── test.py               # 用測試集評估模型（老師提供）
│   ├── rps_svm_model.pkl     # 原版 SVM 模型檔案
│   └── rps_mediapipe_model.pkl  # 新版模型檔案（我們訓練出來的）
│
├── hand_landmarker.task      # MediaPipe 手部偵測的 AI 模型檔案（從網路下載）
├── venv/                     # Python 虛擬環境（隔離套件用，不用管它）
└── README.md                 # 老師提供的說明文件
```

---

## 三、原版程式的問題

老師提供的原版 `train_svm.py` 的做法：

```
圖片 → 轉灰階 → 縮小成 64×64 → 攤平成 4096 個數字 → 丟進 SVM 訓練
```

**問題：** 這樣的特徵包含背景、光線、皮膚顏色等雜訊。
在乾淨的白色背景訓練圖片上可能還好，但攝影機拍到的是真實環境，背景複雜，辨識效果會很差，根本達不到 68%。

原版的 `carema.py` 更是**完全沒有辨識功能**，只是單純顯示攝影機畫面而已。

---

## 四、我們的解決方案：MediaPipe 關節點特徵

### 什麼是 MediaPipe？

MediaPipe 是 Google 開發的電腦視覺工具。它有一個「手部偵測」功能，可以從圖片中找到手，並標出 **21 個關節點**的位置（指尖、指節、手腕等）。

```
原版方式：圖片 4096 個像素數字 → SVM
新版方式：圖片 → MediaPipe 找出 21 個關節點 → 63 個座標數字 (x,y,z × 21) → SVM
```

### 為什麼這樣更好？

- 不管背景是什麼顏色，MediaPipe 只抓手的骨架
- 不受光線明暗影響
- 特徵數量從 4096 個降到 63 個，更精準、更快

---

## 五、我們做了什麼（按步驟）

### 步驟 1：發現 Python 版本問題

- 電腦上安裝的是 Python 3.13，但 MediaPipe 套件只支援到 Python 3.11
- 用 Homebrew 安裝了 Python 3.11：`brew install python@3.11`

### 步驟 2：建立虛擬環境（venv）

虛擬環境的概念：為這個專案建立一個「獨立的 Python 空間」，安裝的套件只在這個專案裡有效，不會影響系統其他地方。

```bash
/opt/homebrew/bin/python3.11 -m venv venv   # 建立虛擬環境
venv/bin/pip install mediapipe scikit-learn opencv-python numpy joblib  # 安裝套件
```

### 步驟 3：下載 MediaPipe 手部模型

MediaPipe 需要一個預訓練的 AI 模型檔案（`hand_landmarker.task`）才能偵測手部關節點。從 Google 的伺服器下載並放在專案根目錄。

### 步驟 4：寫新的訓練腳本 `train_mediapipe.py`

這個腳本做的事：
1. 讀取 `dataset/train/` 裡的每一張圖片
2. 用 MediaPipe 偵測手部，取出 21 個關節點的 x, y, z 座標（共 63 個數字）
3. 用這 63 個數字訓練一個 SVM 分類模型
4. 評估在測試集上的準確率
5. 把訓練好的模型存成 `demo/rps_mediapipe_model.pkl`

**訓練結果：**
| 類別 | Precision | Recall | F1-score |
|------|-----------|--------|----------|
| Rock | 0.69 | 1.00 | 0.82 |
| Paper | 1.00 | 0.55 | 0.71 |
| Scissors | 1.00 | 1.00 | 1.00 |
| **整體準確率** | | | **84.95%** |

遠超老師要求的 68%。

### 步驟 5：改寫 `carema.py` 加上即時辨識

原版只顯示畫面，改寫後：
1. 開啟攝影機
2. 每一幀畫面都用 MediaPipe 偵測手部關節點
3. 把關節點座標丟進訓練好的 SVM 模型
4. 在畫面上方顯示辨識結果和信心值（例如 `Rock ✊  92.3%`）
5. 同時在畫面上畫出手部骨架

---

## 六、如何執行

所有指令都在 `RSP_demo/` 資料夾下執行。

**訓練模型（只需做一次）：**
```bash
venv/bin/python train/train_mediapipe.py
```

**開啟攝影機即時辨識：**
```bash
venv/bin/python demo/carema.py
```
按 `q` 關閉視窗。

---

## 七、名詞解釋

| 名詞 | 解釋 |
|------|------|
| SVM（支持向量機） | 一種機器學習分類演算法，給它一堆有標籤的資料，它學會如何分類新的資料 |
| MediaPipe | Google 的電腦視覺工具，可以偵測手、臉、姿勢等 |
| 關節點 (Landmark) | 手部 21 個特定位置的座標（指尖、指節、手腕） |
| .pkl 檔案 | 訓練好的模型存成的檔案，之後可以直接載入使用，不用重新訓練 |
| venv | Python 虛擬環境，為專案建立獨立的套件空間 |
| Precision | 模型說「這是石頭」的時候，真的是石頭的比例 |
| Recall | 所有真正的石頭圖片裡，模型有認出幾個 |
| F1-score | Precision 和 Recall 的綜合分數 |
