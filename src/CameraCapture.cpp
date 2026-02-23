#include "CameraCapture.h"
#include <iostream>

CameraCapture::CameraCapture()
    : width_(640)
    , height_(480)
    , fps_(60)
    , initialized_(false) {
}

CameraCapture::~CameraCapture() {
    stop();
}

bool CameraCapture::initialize(int width, int height, int fps) {
    try {
        width_ = width;
        height_ = height;
        fps_ = fps;

        // 配置 RGB 串流
        config_.enable_stream(RS2_STREAM_COLOR, width_, height_, RS2_FORMAT_BGR8, fps_);

        // 配置深度串流
        config_.enable_stream(RS2_STREAM_DEPTH, width_, height_, RS2_FORMAT_Z16, fps_);

        // 啟動管線
        std::cout << "Starting RealSense pipeline..." << std::endl;
        pipe_.start(config_);

        // 等待幾幀讓相機穩定
        for (int i = 0; i < 30; i++) {
            pipe_.wait_for_frames();
        }

        initialized_ = true;
        std::cout << "RealSense pipeline started: " << width_ << "x" << height_ << " @ " << fps_ << "fps" << std::endl;

        return true;
    }
    catch (const rs2::error& e) {
        std::cerr << "RealSense error: " << e.what() << std::endl;
        return false;
    }
    catch (const std::exception& e) {
        std::cerr << "Initialization error: " << e.what() << std::endl;
        return false;
    }
}

bool CameraCapture::captureFrame(cv::Mat& rgb_image, cv::Mat& depth_image) {
    if (!initialized_) {
        std::cerr << "Error: Camera not initialized" << std::endl;
        return false;
    }

    try {
        // 等待新幀
        frames_ = pipe_.wait_for_frames();

        // 獲取 RGB 幀
        rs2::video_frame color_frame = frames_.get_color_frame();

        // 轉換為 OpenCV Mat
        rgb_image = cv::Mat(cv::Size(width_, height_), CV_8UC3,
                           (void*)color_frame.get_data(), cv::Mat::AUTO_STEP);

        // 獲取深度幀
        rs2::depth_frame depth_frame = frames_.get_depth_frame();

        // 轉換為 OpenCV Mat
        depth_image = cv::Mat(cv::Size(width_, height_), CV_16UC1,
                             (void*)depth_frame.get_data(), cv::Mat::AUTO_STEP);

        return true;
    }
    catch (const rs2::error& e) {
        std::cerr << "Frame capture error: " << e.what() << std::endl;
        return false;
    }
}

float CameraCapture::getDepth(int x, int y) const {
    if (!initialized_) {
        return 0.0f;
    }

    try {
        rs2::depth_frame depth_frame = frames_.get_depth_frame();

        // 檢查座標範圍
        if (x < 0 || x >= width_ || y < 0 || y >= height_) {
            return 0.0f;
        }

        // 獲取深度值（公尺）
        float depth = depth_frame.get_distance(x, y);
        return depth;
    }
    catch (const rs2::error& e) {
        std::cerr << "Get depth error: " << e.what() << std::endl;
        return 0.0f;
    }
}

void CameraCapture::stop() {
    if (initialized_) {
        try {
            pipe_.stop();
            initialized_ = false;
            std::cout << "Camera stopped" << std::endl;
        }
        catch (const rs2::error& e) {
            std::cerr << "Camera stop error: " << e.what() << std::endl;
        }
    }
}

cv::Mat CameraCapture::getCameraMatrix() const {
    if (!initialized_) {
        return cv::Mat();
    }

    try {
        // 獲取 RGB 相機的內參
        auto profile = pipe_.get_active_profile();
        auto color_stream = profile.get_stream(RS2_STREAM_COLOR).as<rs2::video_stream_profile>();
        rs2_intrinsics intrinsics = color_stream.get_intrinsics();

        // 建立相機內參矩陣
        cv::Mat camera_matrix = (cv::Mat_<double>(3, 3) <<
            intrinsics.fx, 0, intrinsics.ppx,
            0, intrinsics.fy, intrinsics.ppy,
            0, 0, 1);

        return camera_matrix;
    }
    catch (const rs2::error& e) {
        std::cerr << "Get camera matrix error: " << e.what() << std::endl;
        return cv::Mat();
    }
}

cv::Mat CameraCapture::getDistCoeffs() const {
    if (!initialized_) {
        return cv::Mat();
    }

    try {
        // 獲取 RGB 相機的畸變係數
        auto profile = pipe_.get_active_profile();
        auto color_stream = profile.get_stream(RS2_STREAM_COLOR).as<rs2::video_stream_profile>();
        rs2_intrinsics intrinsics = color_stream.get_intrinsics();

        // RealSense 使用 Brown-Conrady 畸變模型
        cv::Mat dist_coeffs = (cv::Mat_<double>(5, 1) <<
            intrinsics.coeffs[0],  // k1
            intrinsics.coeffs[1],  // k2
            intrinsics.coeffs[2],  // p1
            intrinsics.coeffs[3],  // p2
            intrinsics.coeffs[4]); // k3

        return dist_coeffs;
    }
    catch (const rs2::error& e) {
        std::cerr << "Get distortion coeffs error: " << e.what() << std::endl;
        return cv::Mat();
    }
}
