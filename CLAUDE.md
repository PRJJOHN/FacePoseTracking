# Claude Code 專案設定

## 語言偏好
- 主要溝通語言：繁體中文
- 請使用繁體中文回應所有對話和說明

## 程式碼規範

### 日誌輸出 (Logging)
- **所有程式日誌（cout/cerr）必須使用英文**
- **不可使用特殊符號**（如 ✓、✗、●、→、═ 等 Unicode 符號）
- **不可使用中文字元**（避免編碼問題）
- 使用簡單的 ASCII 字元（如 >, -, *, +）

### 編碼設定
- 源代碼檔案：UTF-8（已在 CMakeLists.txt 設定 /utf-8 編譯選項）
- 註解可使用繁體中文
- 字串常數和日誌輸出必須使用英文

### 範例
```cpp
// 正確
std::cout << "Camera initialized successfully" << std::endl;
std::cout << "Resolution: " << width << "x" << height << std::endl;

// 錯誤
std::cout << "相機初始化成功" << std::endl;  // 中文
std::cout << "✓ 相機已就緒" << std::endl;    // 特殊符號 + 中文
```
