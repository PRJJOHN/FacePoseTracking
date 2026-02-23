#include "GazeEstimator.h"
#include <iostream>

GazeEstimator::GazeEstimator()
    : screen_width_(1920)
    , screen_height_(1080)
    , physical_width_(0.53f)
    , calibrated_(false)
    , calibration_error_(0.0f) {
}

GazeEstimator::~GazeEstimator() {
}

void GazeEstimator::setScreenParameters(int screen_width, int screen_height, float physical_width) {
    screen_width_ = screen_width;
    screen_height_ = screen_height;
    physical_width_ = physical_width;

    std::cout << "Screen parameters set: " << screen_width_ << "x" << screen_height_
              << ", physical width: " << physical_width_ << " m" << std::endl;
}

void GazeEstimator::addCalibrationPoint(const cv::Point2f& screen_point,
                                        const EyeTracker::GazeData& gaze_data) {
    if (!gaze_data.valid || !gaze_data.left_eye.detected || !gaze_data.right_eye.detected) {
        std::cerr << "Warning: Invalid gaze data, cannot add calibration point" << std::endl;
        return;
    }

    CalibrationPoint point;
    point.screen_point = screen_point;
    point.iris_left = gaze_data.left_eye.iris_center;
    point.iris_right = gaze_data.right_eye.iris_center;

    // 如果有 3D 深度資訊，使用平均深度
    if (gaze_data.left_eye.iris_center_3d.z > 0 && gaze_data.right_eye.iris_center_3d.z > 0) {
        point.depth = (gaze_data.left_eye.iris_center_3d.z + gaze_data.right_eye.iris_center_3d.z) / 2.0f;
    } else {
        point.depth = 0.6f;  // 預設距離 60 cm
    }

    calibration_points_.push_back(point);

    std::cout << "Calibration point added: screen (" << screen_point.x << ", " << screen_point.y
              << "), total " << calibration_points_.size() << " points" << std::endl;
}

bool GazeEstimator::calibrate() {
    if (calibration_points_.size() < 5) {
        std::cerr << "Error: Insufficient calibration points (minimum 5, recommended 9)" << std::endl;
        return false;
    }

    // 準備資料矩陣
    int n = calibration_points_.size();
    cv::Mat A = cv::Mat::zeros(n, 6, CV_32F);  // 特徵矩陣（多項式特徵）
    cv::Mat B_x = cv::Mat::zeros(n, 1, CV_32F);  // 螢幕 x 座標
    cv::Mat B_y = cv::Mat::zeros(n, 1, CV_32F);  // 螢幕 y 座標

    for (int i = 0; i < n; i++) {
        const auto& point = calibration_points_[i];

        // 計算平均虹膜位置
        float iris_x = (point.iris_left.x + point.iris_right.x) / 2.0f;
        float iris_y = (point.iris_left.y + point.iris_right.y) / 2.0f;

        // 計算眼間距
        float eye_distance = cv::norm(point.iris_left - point.iris_right);

        // 多項式特徵：[1, x, y, x², y², xy]
        A.at<float>(i, 0) = 1.0f;
        A.at<float>(i, 1) = iris_x;
        A.at<float>(i, 2) = iris_y;
        A.at<float>(i, 3) = iris_x * iris_x;
        A.at<float>(i, 4) = iris_y * iris_y;
        A.at<float>(i, 5) = iris_x * iris_y;

        B_x.at<float>(i, 0) = point.screen_point.x;
        B_y.at<float>(i, 0) = point.screen_point.y;
    }

    // 求解最小二乘法（多項式迴歸）
    mapping_matrix_x_ = (A.t() * A).inv() * A.t() * B_x;
    mapping_matrix_y_ = (A.t() * A).inv() * A.t() * B_y;

    // 計算校準誤差
    float sum_error = 0.0f;
    for (int i = 0; i < n; i++) {
        cv::Point2f predicted = estimateGazePoint(
            EyeTracker::GazeData{
                {{calibration_points_[i].iris_left}, {}, 0, 0, true},
                {{calibration_points_[i].iris_right}, {}, 0, 0, true},
                {},
                cv::Rect(),
                true
            }
        );

        float error = cv::norm(predicted - calibration_points_[i].screen_point);
        sum_error += error;
    }

    calibration_error_ = sum_error / n;

    // 轉換為公分（假設螢幕寬度）
    float pixels_per_cm = screen_width_ / (physical_width_ * 100.0f);
    float error_cm = calibration_error_ / pixels_per_cm;

    calibrated_ = true;

    std::cout << "Calibration completed!" << std::endl;
    std::cout << "  Points used: " << n << std::endl;
    std::cout << "  Average error: " << calibration_error_ << " pixels (~"
              << error_cm << " cm)" << std::endl;

    return true;
}

cv::Point2f GazeEstimator::estimateGazePoint(const EyeTracker::GazeData& gaze_data) {
    cv::Point2f result(0, 0);

    if (!calibrated_ || !gaze_data.valid) {
        return result;
    }

    // 計算平均虹膜位置
    float iris_x = (gaze_data.left_eye.iris_center.x + gaze_data.right_eye.iris_center.x) / 2.0f;
    float iris_y = (gaze_data.left_eye.iris_center.y + gaze_data.right_eye.iris_center.y) / 2.0f;

    // 構建特徵向量
    cv::Mat features = (cv::Mat_<float>(6, 1) <<
        1.0f,
        iris_x,
        iris_y,
        iris_x * iris_x,
        iris_y * iris_y,
        iris_x * iris_y
    );

    // 應用映射模型
    result.x = mapping_matrix_x_.dot(features);
    result.y = mapping_matrix_y_.dot(features);

    // 限制在螢幕範圍內
    result.x = std::max(0.0f, std::min(static_cast<float>(screen_width_), result.x));
    result.y = std::max(0.0f, std::min(static_cast<float>(screen_height_), result.y));

    return result;
}

void GazeEstimator::clearCalibration() {
    calibration_points_.clear();
    calibrated_ = false;
    calibration_error_ = 0.0f;
    mapping_matrix_x_.release();
    mapping_matrix_y_.release();

    std::cout << "Calibration data cleared" << std::endl;
}
