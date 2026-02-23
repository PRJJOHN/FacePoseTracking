#pragma once

#include <librealsense2/rs.hpp>
#include <opencv2/opencv.hpp>
#include <string>

/**
 * RealSense 相機擷取類別
 * 負責從 RealSense D415 擷取 RGB 和深度串流
 */
class CameraCapture {
public:
    CameraCapture();
    ~CameraCapture();

    /**
     * 初始化相機
     * @param width RGB 影像寬度（預設 640）
     * @param height RGB 影像高度（預設 480）
     * @param fps 幀率（預設 60）
     * @return 成功返回 true
     */
    bool initialize(int width = 640, int height = 480, int fps = 60);

    /**
     * 擷取一幀影像
     * @param rgb_image 輸出 RGB 影像
     * @param depth_image 輸出深度影像
     * @return 成功返回 true
     */
    bool captureFrame(cv::Mat& rgb_image, cv::Mat& depth_image);

    /**
     * 獲取深度值（公尺）
     * @param x 像素 x 座標
     * @param y 像素 y 座標
     * @return 深度值（公尺），失敗返回 0
     */
    float getDepth(int x, int y) const;

    /**
     * 停止相機
     */
    void stop();

    /**
     * 檢查相機是否已初始化
     */
    bool isInitialized() const { return initialized_; }

    /**
     * 獲取 RGB 相機內參矩陣
     */
    cv::Mat getCameraMatrix() const;

    /**
     * 獲取畸變係數
     */
    cv::Mat getDistCoeffs() const;

private:
    rs2::pipeline pipe_;
    rs2::config config_;
    rs2::frameset frames_;

    int width_;
    int height_;
    int fps_;
    bool initialized_;
};
