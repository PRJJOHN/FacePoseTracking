#pragma once

#include <opencv2/opencv.hpp>
#include <dlib/opencv.h>
#include <dlib/image_processing/frontal_face_detector.h>
#include <dlib/image_processing.h>
#include <vector>

/**
 * 頭部姿態估計器
 * 使用 PnP 算法估計頭部的旋轉和平移
 */
class HeadPoseEstimator {
public:
    struct Pose {
        cv::Mat rotation;        // 3x3 旋轉矩陣
        cv::Mat translation;     // 3x1 平移向量
        cv::Mat rvec;            // 旋轉向量
        cv::Mat tvec;            // 平移向量
        bool valid;              // 姿態是否有效
    };

    HeadPoseEstimator();
    ~HeadPoseEstimator();

    /**
     * 初始化估計器
     * @param image_width 影像寬度（用於計算相機內參）
     * @param image_height 影像高度
     * @param model_path dlib 預訓練模型路徑
     */
    void initialize(int image_width, int image_height,
                   const std::string& model_path = "shape_predictor_68_face_landmarks.dat");

    /**
     * 估計頭部姿態（使用 dlib 自動檢測臉部）
     * @param rgb_image RGB 影像
     * @param depth_image 深度影像（可選）
     * @return 頭部姿態
     */
    Pose estimatePose(const cv::Mat& rgb_image,
                     const cv::Mat& depth_image = cv::Mat());

    /**
     * 估計頭部姿態（使用給定的臉部區域）
     * @param face_rect 臉部區域
     * @param depth_image 深度影像（可選，用於精化）
     * @param rgb_image RGB 影像（用於 dlib 檢測）
     * @return 頭部姿態
     */
    Pose estimatePoseWithRect(const cv::Rect& face_rect,
                              const cv::Mat& rgb_image,
                              const cv::Mat& depth_image = cv::Mat());

    /**
     * 設定相機內參
     */
    void setCameraMatrix(const cv::Mat& camera_matrix);
    void setDistCoeffs(const cv::Mat& dist_coeffs);

    /**
     * 獲取最後一次檢測的 68 個關鍵點
     */
    std::vector<cv::Point2f> getLastLandmarks() const { return last_landmarks_; }

    /**
     * 設定檢測間隔（幀數）
     * @param interval 每隔多少幀重新檢測一次（其他幀使用光流追蹤）
     */
    void setDetectionInterval(int interval) { detection_interval_ = interval; }

private:
    /**
     * 使用 dlib 檢測 68 個臉部關鍵點
     */
    std::vector<cv::Point2f> detect68Landmarks(const cv::Mat& rgb_image,
                                                const cv::Rect& face_rect);

    /**
     * 使用深度信息精化 2D 關鍵點
     */
    void refine2DLandmarks(std::vector<cv::Point2f>& landmarks,
                           const cv::Mat& depth_image);

    /**
     * 平滑姿態（時間濾波）
     */
    void smoothPose(Pose& pose);

    /**
     * 內部 PnP 求解方法
     */
    Pose solvePnPInternal(const std::vector<cv::Point2f>& image_points,
                         const cv::Mat& depth_image);

    // 標準 3D 臉部模型點（基於平均臉部）
    std::vector<cv::Point3f> model_points_3d_;

    // 相機內參
    cv::Mat camera_matrix_;
    cv::Mat dist_coeffs_;

    // 上一幀的姿態（用於平滑）
    Pose last_pose_;

    // 平滑參數
    float smoothing_factor_;

    // dlib 臉部檢測器和形狀預測器
    dlib::frontal_face_detector face_detector_;
    dlib::shape_predictor shape_predictor_;

    // 保存最後一次檢測的 68 個關鍵點
    std::vector<cv::Point2f> last_landmarks_;

    // 光流追蹤相關
    cv::Mat last_gray_frame_;
    int frame_counter_;
    int detection_interval_;  // 每隔多少幀重新檢測

    bool initialized_;
};
