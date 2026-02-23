#pragma once

#include <opencv2/opencv.hpp>
#include <vector>

/**
 * 眼球追蹤器類別
 * 使用 OpenCV 進行眼部偵測和虹膜追蹤
 */
class EyeTracker {
public:
    struct EyeData {
        cv::Point2f iris_center;      // 虹膜中心（2D）
        cv::Point3f iris_center_3d;   // 虹膜中心（3D，結合深度）
        float iris_radius;             // 虹膜半徑
        float eye_openness;            // 眼睛開合度 (0-1)
        bool detected;                 // 是否成功偵測
    };

    struct GazeData {
        EyeData left_eye;
        EyeData right_eye;
        cv::Point2f gaze_direction;    // 注視方向（2D 向量）
        cv::Rect face_rect;             // 臉部區域
        bool valid;                     // 資料是否有效
    };

    EyeTracker();
    ~EyeTracker();

    /**
     * 初始化眼球追蹤器
     * @return 成功返回 true
     */
    bool initialize();

    /**
     * 處理一幀影像，追蹤眼部
     * @param rgb_image RGB 影像
     * @param depth_image 深度影像（可選）
     * @return 眼部追蹤資料
     */
    GazeData processFrame(const cv::Mat& rgb_image, const cv::Mat& depth_image = cv::Mat());

    /**
     * 在影像上繪製追蹤結果
     * @param image 要繪製的影像
     * @param gaze_data 眼部追蹤資料
     */
    void drawResults(cv::Mat& image, const GazeData& gaze_data);

private:
    /**
     * 偵測人臉
     */
    bool detectFace(const cv::Mat& image, cv::Rect& face_rect);

    /**
     * 偵測眼睛區域
     */
    bool detectEyes(const cv::Mat& face_roi, cv::Rect& left_eye, cv::Rect& right_eye);

    /**
     * 追蹤虹膜
     */
    bool trackIris(const cv::Mat& eye_roi, EyeData& eye_data);

    /**
     * 計算眼睛開合度
     */
    float calculateEyeOpenness(const cv::Mat& eye_roi);

    cv::CascadeClassifier face_cascade_;
    cv::CascadeClassifier eye_cascade_;

    bool initialized_;
};
