#pragma once

#include "EyeTracker.h"
#include <opencv2/opencv.hpp>
#include <vector>

/**
 * 注視點估計器
 * 將眼球座標轉換為螢幕座標
 */
class GazeEstimator {
public:
    struct CalibrationPoint {
        cv::Point2f screen_point;     // 螢幕上的校準點
        cv::Point2f iris_left;        // 左眼虹膜位置
        cv::Point2f iris_right;       // 右眼虹膜位置
        float depth;                   // 頭部深度
    };

    GazeEstimator();
    ~GazeEstimator();

    /**
     * 設定螢幕參數
     * @param screen_width 螢幕寬度（像素）
     * @param screen_height 螢幕高度（像素）
     * @param physical_width 螢幕實際寬度（公尺）
     */
    void setScreenParameters(int screen_width, int screen_height, float physical_width);

    /**
     * 添加校準點
     * @param screen_point 螢幕上的點
     * @param gaze_data 眼部追蹤資料
     */
    void addCalibrationPoint(const cv::Point2f& screen_point, const EyeTracker::GazeData& gaze_data);

    /**
     * 執行校準（計算映射模型）
     * @return 成功返回 true
     */
    bool calibrate();

    /**
     * 估計螢幕上的注視點
     * @param gaze_data 眼部追蹤資料
     * @return 螢幕座標（像素）
     */
    cv::Point2f estimateGazePoint(const EyeTracker::GazeData& gaze_data);

    /**
     * 清除校準資料
     */
    void clearCalibration();

    /**
     * 檢查是否已校準
     */
    bool isCalibrated() const { return calibrated_; }

    /**
     * 獲取校準誤差（公分）
     */
    float getCalibrationError() const { return calibration_error_; }

private:
    std::vector<CalibrationPoint> calibration_points_;

    // 多項式映射係數
    cv::Mat mapping_matrix_x_;
    cv::Mat mapping_matrix_y_;

    int screen_width_;
    int screen_height_;
    float physical_width_;

    bool calibrated_;
    float calibration_error_;
};
