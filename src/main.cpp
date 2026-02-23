#include "CameraCapture.h"
#include "GazeEstimator.h"
#include "HeadPoseEstimator.h"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>

int main(int argc, char** argv) {
    std::cout << "Eye Gaze Tracking System" << std::endl;
    std::cout << "Target: 640x480 @ 60fps, accuracy +/- 3-4 cm" << std::endl;
    std::cout << std::endl;

    // 初始化相機
    CameraCapture camera;
    std::cout << "Initializing RealSense D415..." << std::endl;
    if (!camera.initialize(640, 480, 60)) {
        std::cerr << "Error: Failed to initialize camera" << std::endl;
        return -1;
    }
    std::cout << "Camera initialized successfully" << std::endl;

    // 初始化注視點估計器
    GazeEstimator estimator;
    // 假設 24 吋螢幕，1920x1080，實際寬度 53 cm
    estimator.setScreenParameters(1920, 1080, 0.53f);

    // 初始化頭部姿態估計器（使用 PnP + 真實相機內參）
    HeadPoseEstimator pose_estimator;
    std::cout << "Initializing head pose estimator (PnP)..." << std::endl;
    pose_estimator.initialize(640, 480);

    // 設定真實的相機內參（從 RealSense 獲取）
    cv::Mat camera_matrix = camera.getCameraMatrix();
    cv::Mat dist_coeffs = camera.getDistCoeffs();
    if (!camera_matrix.empty()) {
        pose_estimator.setCameraMatrix(camera_matrix);
        pose_estimator.setDistCoeffs(dist_coeffs);
        std::cout << "Using real camera intrinsics from RealSense" << std::endl;
    } else {
        std::cout << "Using estimated camera intrinsics" << std::endl;
    }
    std::cout << "Head pose estimator initialized" << std::endl;

    std::cout << std::endl;
    std::cout << "Key bindings:" << std::endl;
    std::cout << "  c - Start calibration (9 points)" << std::endl;
    std::cout << "  r - Reset calibration" << std::endl;
    std::cout << "  q/ESC - Quit" << std::endl;
    std::cout << std::endl;

    // 主迴圈
    cv::Mat rgb_image, depth_image;
    bool running = true;
    bool calibrating = false;
    int calibration_step = 0;

    // FPS 計算
    auto last_time = std::chrono::high_resolution_clock::now();
    int frame_count = 0;
    float fps = 0.0f;

    // 頭部姿態追蹤
    HeadPoseEstimator::Pose head_pose;
    head_pose.valid = false;

    while (running) {
        // 擷取影像
        if (!camera.captureFrame(rgb_image, depth_image)) {
            std::cerr << "Warning: Failed to capture frame" << std::endl;
            continue;
        }

        // 使用 dlib + PnP 估計頭部姿態（完全使用 dlib 檢測，更穩定）
        float pose_time_ms = 0.0f;

        auto pose_start = std::chrono::high_resolution_clock::now();
        head_pose = pose_estimator.estimatePose(rgb_image, depth_image);
        auto pose_end = std::chrono::high_resolution_clock::now();
        pose_time_ms = std::chrono::duration<float, std::milli>(pose_end - pose_start).count();

        // 繪製追蹤結果
        cv::Mat display = rgb_image.clone();

        // 繪製 dlib 68 個關鍵點（如果有檢測到）
        std::vector<cv::Point2f> landmarks = pose_estimator.getLastLandmarks();
        if (!landmarks.empty()) {
            for (size_t i = 0; i < landmarks.size(); ++i) {
                // 繪製關鍵點
                cv::circle(display, landmarks[i], 2, cv::Scalar(0, 255, 255), -1);

                // 可選：顯示點的索引（只顯示關鍵的點）
                if (i == 30 || i == 8 || i == 36 || i == 45 || i == 48 || i == 54) {
                    cv::putText(display, std::to_string(i), landmarks[i] + cv::Point2f(5, -5),
                               cv::FONT_HERSHEY_SIMPLEX, 0.3, cv::Scalar(255, 255, 0), 1);
                }
            }
        }

        // 繪製頭部姿態座標軸（如果姿態估計有效）
        if (head_pose.valid) {
            // 使用 OpenCV 的 projectPoints 繪製座標軸
            // 定義 3D 座標軸（原點在鼻尖）
            std::vector<cv::Point3f> axis_points_3d;
            axis_points_3d.push_back(cv::Point3f(0, 0, 0));           // 原點
            axis_points_3d.push_back(cv::Point3f(0.08f, 0, 0));       // X 軸（紅色）
            axis_points_3d.push_back(cv::Point3f(0, 0.08f, 0));       // Y 軸（綠色）
            axis_points_3d.push_back(cv::Point3f(0, 0, 0.08f));       // Z 軸（藍色）

            // 投影到 2D
            std::vector<cv::Point2f> axis_points_2d;

            // 相機內參
            float focal_length = rgb_image.cols * 1.0f;
            cv::Point2f center(rgb_image.cols / 2.0f, rgb_image.rows / 2.0f);
            cv::Mat camera_matrix = (cv::Mat_<double>(3, 3) <<
                focal_length, 0, center.x,
                0, focal_length, center.y,
                0, 0, 1);
            cv::Mat dist_coeffs = cv::Mat::zeros(5, 1, CV_64F);

            cv::projectPoints(
                axis_points_3d,
                head_pose.rvec,
                head_pose.tvec,
                camera_matrix,
                dist_coeffs,
                axis_points_2d
            );

            // 繪製座標軸
            if (axis_points_2d.size() == 4) {
                cv::Point2f origin = axis_points_2d[0];

                // X 軸（紅色）
                cv::arrowedLine(display, origin, axis_points_2d[1],
                               cv::Scalar(0, 0, 255), 3, cv::LINE_AA, 0, 0.3);
                cv::putText(display, "X", axis_points_2d[1], cv::FONT_HERSHEY_SIMPLEX,
                           0.6, cv::Scalar(0, 0, 255), 2);

                // Y 軸（綠色）
                cv::arrowedLine(display, origin, axis_points_2d[2],
                               cv::Scalar(0, 255, 0), 3, cv::LINE_AA, 0, 0.3);
                cv::putText(display, "Y", axis_points_2d[2], cv::FONT_HERSHEY_SIMPLEX,
                           0.6, cv::Scalar(0, 255, 0), 2);

                // Z 軸（藍色）
                cv::arrowedLine(display, origin, axis_points_2d[3],
                               cv::Scalar(255, 0, 0), 3, cv::LINE_AA, 0, 0.3);
                cv::putText(display, "Z", axis_points_2d[3], cv::FONT_HERSHEY_SIMPLEX,
                           0.6, cv::Scalar(255, 0, 0), 2);
            }
        }

        // 注視點估計功能已暫時移除（需要眼睛追蹤）
        // 目前專注於頭部姿態估計

        // 計算 FPS
        frame_count++;
        auto current_time = std::chrono::high_resolution_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            current_time - last_time).count();

        if (elapsed >= 1000) {
            fps = frame_count * 1000.0f / elapsed;
            frame_count = 0;
            last_time = current_time;
        }

        // 顯示資訊
        cv::putText(display, "FPS: " + std::to_string(static_cast<int>(fps)),
                   cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.7,
                   cv::Scalar(0, 255, 255), 2);

        // 顯示追蹤模式
        std::string mode = (frame_count % 10 == 0) ? "Detection" : "Tracking";
        cv::putText(display, "Mode: " + mode, cv::Point(10, 60),
                   cv::FONT_HERSHEY_SIMPLEX, 0.7,
                   (frame_count % 10 == 0) ? cv::Scalar(0, 255, 0) : cv::Scalar(100, 200, 200), 2);

        // 顯示頭部姿態信息
        if (head_pose.valid) {
            cv::putText(display, "Face: Detected", cv::Point(10, 90),
                       cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);

            // 顯示平移向量
            double tx = head_pose.tvec.at<double>(0);
            double ty = head_pose.tvec.at<double>(1);
            double tz = head_pose.tvec.at<double>(2);
            char trans_text[128];
            snprintf(trans_text, sizeof(trans_text), "Position: [%.3f, %.3f, %.3f] m",
                    tx, ty, tz);
            cv::putText(display, trans_text, cv::Point(10, 150),
                       cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(200, 200, 255), 1);

            // 將旋轉矩陣轉換為歐拉角（度數）
            cv::Mat R = head_pose.rotation;
            double pitch = atan2(-R.at<double>(2, 0),
                               sqrt(R.at<double>(0, 0) * R.at<double>(0, 0) +
                                    R.at<double>(1, 0) * R.at<double>(1, 0))) * 180.0 / CV_PI;
            double yaw = atan2(R.at<double>(1, 0), R.at<double>(0, 0)) * 180.0 / CV_PI;
            double roll = atan2(R.at<double>(2, 1), R.at<double>(2, 2)) * 180.0 / CV_PI;

            char rot_text[128];
            snprintf(rot_text, sizeof(rot_text), "Rotation: Pitch=%.1f Yaw=%.1f Roll=%.1f deg",
                    pitch, yaw, roll);
            cv::putText(display, rot_text, cv::Point(10, 180),
                       cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(200, 200, 255), 1);

            // 顯示性能分析
            char perf_text[128];
            snprintf(perf_text, sizeof(perf_text), "Pose: %.1f ms (dlib 68pts + PnP)",
                    pose_time_ms);
            cv::putText(display, perf_text, cv::Point(10, 210),
                       cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 0), 2);
        } else {
            cv::putText(display, "Face: Not Detected", cv::Point(10, 90),
                       cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2);
        }

        // 顯示影像
        cv::imshow("Eye Gaze Tracker", display);

        // 處理按鍵
        int key = cv::waitKey(1);
        if (key == 'q' || key == 27) {  // 'q' 或 ESC
            running = false;
        } else if (key == 'c') {
            std::cout << "Starting calibration procedure..." << std::endl;
            // TODO: 實作校準流程
        } else if (key == 'r') {
            // 重置校準
            estimator.clearCalibration();
            std::cout << "Calibration reset" << std::endl;
        }
    }

    camera.stop();
    cv::destroyAllWindows();

    std::cout << std::endl;
    std::cout << "Program terminated" << std::endl;
    return 0;
}
