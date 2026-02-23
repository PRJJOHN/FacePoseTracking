#include "EyeTracker.h"
#include <iostream>

EyeTracker::EyeTracker()
    : initialized_(false) {
}

EyeTracker::~EyeTracker() {
}

bool EyeTracker::initialize() {
    try {
        // 載入人臉檢測器（Haar Cascade）
        std::string opencv_data_path = "D:/lips_metric_project/flutter_vision_win_deps/opencv/etc/haarcascades/";
        std::string face_cascade_path = opencv_data_path + "haarcascade_frontalface_default.xml";

        if (!face_cascade_.load(face_cascade_path)) {
            std::cerr << "Error: Failed to load face cascade file" << std::endl;
            std::cerr << "Path: " << face_cascade_path << std::endl;
            return false;
        }

        // 載入眼睛檢測器
        std::string eye_cascade_path = opencv_data_path + "haarcascade_eye.xml";
        if (!eye_cascade_.load(eye_cascade_path)) {
            std::cerr << "Error: Failed to load eye cascade file" << std::endl;
            std::cerr << "Path: " << eye_cascade_path << std::endl;
            return false;
        }

        initialized_ = true;
        std::cout << "Eye tracker initialized successfully" << std::endl;
        return true;
    }
    catch (const cv::Exception& e) {
        std::cerr << "OpenCV error: " << e.what() << std::endl;
        return false;
    }
}

EyeTracker::GazeData EyeTracker::processFrame(const cv::Mat& rgb_image, const cv::Mat& depth_image) {
    GazeData result;
    result.valid = false;

    if (!initialized_ || rgb_image.empty()) {
        return result;
    }

    // 轉換為灰階
    cv::Mat gray;
    cv::cvtColor(rgb_image, gray, cv::COLOR_BGR2GRAY);

    // 直方圖均衡化（改善光線不均）
    cv::equalizeHist(gray, gray);

    // 偵測人臉
    cv::Rect face_rect;
    if (!detectFace(gray, face_rect)) {
        // 調試輸出
        static int frame_count = 0;
        if (frame_count++ % 30 == 0) {  // 每秒輸出一次（假設30fps）
            std::cout << "Debug: Face not detected" << std::endl;
        }
        return result;
    }

    // 保存臉部矩形到結果
    result.face_rect = face_rect;

    // 提取人臉 ROI
    cv::Mat face_roi = gray(face_rect);

    // 偵測眼睛區域（可選，現在主要用 dlib）
    cv::Rect left_eye_rect, right_eye_rect;
    if (!detectEyes(face_roi, left_eye_rect, right_eye_rect)) {
        // 眼睛未偵測到，但臉部已偵測，仍然返回 valid
        result.valid = true;  // 只要臉部偵測到就算有效
        return result;
    }

    // 調整眼睛座標到原始影像
    left_eye_rect.x += face_rect.x;
    left_eye_rect.y += face_rect.y;
    right_eye_rect.x += face_rect.x;
    right_eye_rect.y += face_rect.y;

    // 追蹤左眼虹膜
    cv::Mat left_eye_roi = gray(left_eye_rect);
    if (!trackIris(left_eye_roi, result.left_eye)) {
        return result;
    }
    result.left_eye.iris_center.x += left_eye_rect.x;
    result.left_eye.iris_center.y += left_eye_rect.y;

    // 追蹤右眼虹膜
    cv::Mat right_eye_roi = gray(right_eye_rect);
    if (!trackIris(right_eye_roi, result.right_eye)) {
        return result;
    }
    result.right_eye.iris_center.x += right_eye_rect.x;
    result.right_eye.iris_center.y += right_eye_rect.y;

    // 如果有深度影像，獲取 3D 座標
    if (!depth_image.empty()) {
        // TODO: 從深度影像獲取 3D 座標（將由 ICP Refinement 處理）
    }

    // 計算注視方向（簡化版本，基於虹膜位置）
    cv::Point2f left_center(left_eye_rect.x + left_eye_rect.width / 2.0f,
                           left_eye_rect.y + left_eye_rect.height / 2.0f);
    cv::Point2f right_center(right_eye_rect.x + right_eye_rect.width / 2.0f,
                            right_eye_rect.y + right_eye_rect.height / 2.0f);

    result.gaze_direction.x = (result.left_eye.iris_center.x - left_center.x +
                               result.right_eye.iris_center.x - right_center.x) / 2.0f;
    result.gaze_direction.y = (result.left_eye.iris_center.y - left_center.y +
                               result.right_eye.iris_center.y - right_center.y) / 2.0f;

    result.valid = true;
    return result;
}

bool EyeTracker::detectFace(const cv::Mat& image, cv::Rect& face_rect) {
    std::vector<cv::Rect> faces;

    // 偵測人臉（調整參數以提高檢測率）
    face_cascade_.detectMultiScale(image, faces,
                                  1.05,  // scaleFactor: 更小的值 = 更仔細搜索
                                  3,     // minNeighbors: 降低以提高檢測率
                                  0,
                                  cv::Size(80, 80),      // minSize: 降低最小尺寸
                                  cv::Size(400, 400));   // maxSize: 限制最大尺寸

    if (faces.empty()) {
        return false;
    }

    // 選擇最大的臉
    face_rect = faces[0];
    for (size_t i = 1; i < faces.size(); i++) {
        if (faces[i].area() > face_rect.area()) {
            face_rect = faces[i];
        }
    }

    return true;
}

bool EyeTracker::detectEyes(const cv::Mat& face_roi, cv::Rect& left_eye, cv::Rect& right_eye) {
    std::vector<cv::Rect> eyes;

    // 只在臉部上半部偵測眼睛（擴大範圍到上 60%）
    int upper_height = static_cast<int>(face_roi.rows * 0.6);
    cv::Mat upper_face = face_roi(cv::Rect(0, 0, face_roi.cols, upper_height));

    // 調整參數以提高眼睛檢測率
    eye_cascade_.detectMultiScale(upper_face, eyes,
                                  1.05,  // scaleFactor: 更仔細搜索
                                  2,     // minNeighbors: 降低以提高檢測率
                                  0,
                                  cv::Size(15, 15),      // minSize: 降低最小尺寸
                                  cv::Size(80, 80));     // maxSize: 限制眼睛大小

    if (eyes.size() < 2) {
        return false;
    }

    // 排序：左眼在右邊（影像中），右眼在左邊
    if (eyes[0].x < eyes[1].x) {
        right_eye = eyes[0];
        left_eye = eyes[1];
    } else {
        left_eye = eyes[0];
        right_eye = eyes[1];
    }

    return true;
}

bool EyeTracker::trackIris(const cv::Mat& eye_roi, EyeData& eye_data) {
    // 二值化處理（虹膜通常是較暗的區域）
    cv::Mat binary;
    cv::threshold(eye_roi, binary, 50, 255, cv::THRESH_BINARY_INV);

    // 形態學操作去除雜訊
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    cv::morphologyEx(binary, binary, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(binary, binary, cv::MORPH_CLOSE, kernel);

    // 尋找輪廓
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(binary, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    if (contours.empty()) {
        eye_data.detected = false;
        return false;
    }

    // 找最大輪廓（假設是虹膜）
    int max_idx = 0;
    double max_area = cv::contourArea(contours[0]);
    for (size_t i = 1; i < contours.size(); i++) {
        double area = cv::contourArea(contours[i]);
        if (area > max_area) {
            max_area = area;
            max_idx = i;
        }
    }

    // 計算輪廓的中心和半徑
    cv::Moments m = cv::moments(contours[max_idx]);
    if (m.m00 == 0) {
        eye_data.detected = false;
        return false;
    }

    eye_data.iris_center.x = m.m10 / m.m00;
    eye_data.iris_center.y = m.m01 / m.m00;
    eye_data.iris_radius = std::sqrt(max_area / CV_PI);

    // 計算眼睛開合度
    eye_data.eye_openness = calculateEyeOpenness(eye_roi);

    eye_data.detected = true;
    return true;
}

float EyeTracker::calculateEyeOpenness(const cv::Mat& eye_roi) {
    // 簡單的眼睛開合度估計（基於平均亮度）
    cv::Scalar mean_val = cv::mean(eye_roi);
    float openness = mean_val[0] / 255.0f;

    // 限制在 0-1 範圍
    openness = std::max(0.0f, std::min(1.0f, openness));

    return openness;
}

void EyeTracker::drawResults(cv::Mat& image, const GazeData& gaze_data) {
    if (!gaze_data.valid) {
        return;
    }

    // 繪製左眼虹膜
    if (gaze_data.left_eye.detected) {
        cv::circle(image, gaze_data.left_eye.iris_center,
                  static_cast<int>(gaze_data.left_eye.iris_radius),
                  cv::Scalar(0, 255, 0), 2);
        cv::circle(image, gaze_data.left_eye.iris_center, 2,
                  cv::Scalar(0, 0, 255), -1);
    }

    // 繪製右眼虹膜
    if (gaze_data.right_eye.detected) {
        cv::circle(image, gaze_data.right_eye.iris_center,
                  static_cast<int>(gaze_data.right_eye.iris_radius),
                  cv::Scalar(0, 255, 0), 2);
        cv::circle(image, gaze_data.right_eye.iris_center, 2,
                  cv::Scalar(0, 0, 255), -1);
    }

    // 繪製注視方向向量
    cv::Point2f eye_center = (gaze_data.left_eye.iris_center +
                             gaze_data.right_eye.iris_center) * 0.5f;
    cv::Point2f gaze_end = eye_center + gaze_data.gaze_direction * 3.0f;

    cv::arrowedLine(image, eye_center, gaze_end,
                   cv::Scalar(255, 0, 0), 2);
}
