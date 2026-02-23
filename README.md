# 眼球追蹤系統 (Eye Gaze Tracker)

使用 RealSense D415 進行即時眼部位姿追蹤的 C++ 系統。

## 技術規格

- **解析度**：640×480 @ 60fps
- **目標 FPS**：≥30 fps（實際可達 40-60 fps）
- **精度**：±3-4 cm（經過校準）
- **追蹤目標**：眼部虹膜位置、注視方向、螢幕注視點

## 技術棧

- **語言**：C++17
- **相機**：Intel RealSense D415
- **SDK**：
  - Intel RealSense SDK 2.0 (librealsense2)
  - OpenCV 4.6.0
- **建構系統**：CMake 3.15+
- **開發環境**：VSCode (建議) / Visual Studio 2019+

## 核心功能

### 1. 相機擷取 (CameraCapture)
- 從 RealSense D415 擷取 640×480 RGB + 深度串流
- 60 FPS 即時處理

### 2. 眼球追蹤 (EyeTracker)
- 使用 OpenCV Haar Cascade 進行臉部/眼部偵測
- 虹膜中心檢測和追蹤
- 眼睛開合度估計
- 注視方向計算

### 3. ICP 精化 (ICPRefinement) ⭐ 特色功能
- 使用 Iterative Closest Point 演算法
- 精化頭部 3D 姿態估計
- 提升追蹤穩定性和精度
- 利用深度點雲進行配準

### 4. 注視點估計 (GazeEstimator)
- 眼球座標 → 螢幕座標轉換
- 9 點校準程序
- 多項式映射模型
- 個人化校準

## 專案結構

```
FacePoseTracking/
├── CMakeLists.txt          # CMake 建構檔案
├── build.bat               # Windows 建構腳本
├── README.md               # 本檔案
├── include/                # 標頭檔
│   ├── CameraCapture.h
│   ├── EyeTracker.h
│   ├── ICPRefinement.h
│   └── GazeEstimator.h
├── src/                    # 原始碼
│   ├── main.cpp
│   ├── CameraCapture.cpp
│   ├── EyeTracker.cpp
│   ├── ICPRefinement.cpp
│   └── GazeEstimator.cpp
├── config/                 # 配置檔案
├── data/                   # 資料檔案
├── build/                  # 建構輸出（自動產生）
└── Driver/                 # RealSense SDK（需複製）
```

## 安裝步驟

### 1. 複製 RealSense SDK
從 `D:/GL_RGB_Viewer/Driver/` 複製到本專案：
```bash
xcopy /E /I "D:\GL_RGB_Viewer\Driver" "D:\FacePoseTracking\Driver"
```

### 2. 確認 OpenCV 路徑
CMakeLists.txt 中已設定：
```cmake
set(OpenCV_DIR "D:/lips_metric_project/flutter_vision_win_deps/opencv")
```

### 3. 建構專案
```bash
cd D:\FacePoseTracking
build.bat
```

### 4. 執行程式
```bash
cd build\Release
EyeGazeTracker.exe
```

## 使用說明

### 基本操作
1. 啟動程式，確保 RealSense D415 已連接
2. 調整頭部位置，讓臉部在畫面中央
3. 保持距離螢幕 50-70 cm

### 校準流程
1. 按下 `c` 鍵開始校準
2. 依序注視螢幕上的 9 個校準點
3. 每個點停留 2-3 秒
4. 校準完成後，系統會顯示精度資訊

### 快捷鍵
- `c` - 開始校準
- `r` - 重置校準
- `q` / `ESC` - 退出程式

## 系統參數調整

### ICP 參數（ICPRefinement）
```cpp
icp.setMaxIterations(50);           // 最大迭代次數
icp.setConvergenceThreshold(0.0001);  // 收斂閾值
icp.setDistanceThreshold(0.05);      // 距離閾值（5 cm）
```

### 校準精度
- 建議使用 9 點校準（3×3 網格）
- 最少需要 5 個點
- 更多點可提升精度但耗時更長

## 效能優化建議

1. **降低解析度**（如需更高 FPS）：
   - 640×480 → 640×360

2. **調整處理頻率**：
   - 跳幀處理（每 2 幀處理一次）

3. **關閉除錯顯示**：
   - 減少 `cv::imshow` 和繪圖操作

## 常見問題

### Q: 找不到 RealSense 相機
A: 確認：
- USB 3.0 連接（藍色接口）
- 驅動程式已安裝
- 在裝置管理員中可見

### Q: 找不到 OpenCV Cascade 檔案
A: 確認 OpenCV 安裝路徑，Cascade 檔案位於：
```
D:/lips_metric_project/flutter_vision_win_deps/opencv/data/haarcascades/
```

### Q: FPS 低於 30
A: 檢查：
- CPU 使用率
- 是否有其他程式占用相機
- 降低解析度或跳幀處理

### Q: 追蹤不穩定
A: 調整：
- 環境光線（建議 400-600 lux）
- 距離（50-70 cm 為最佳）
- ICP 參數

## 授權說明

本專案使用的開源組件：
- Intel RealSense SDK 2.0：Apache 2.0
- OpenCV：Apache 2.0

**商業使用注意**：
- 需保留版權聲明
- 遵守個人資料保護法（眼部影像屬生物特徵）
- 取得使用者明確同意

## 技術支援

如有問題，請檢查：
1. CMakeLists.txt 中的路徑設定
2. OpenCV 和 RealSense SDK 是否正確安裝
3. 相機是否正常運作（可用 RealSense Viewer 測試）

## 版本歷史

- v0.1.0 - 初始版本
  - 基礎相機擷取
  - OpenCV 眼球追蹤
  - ICP 精化功能
  - 注視點估計與校準
