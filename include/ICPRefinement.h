#pragma once

#include <opencv2/opencv.hpp>
#include <vector>

/**
 * ICP (Iterative Closest Point) 精化模組
 * 使用深度點雲進行頭部姿態的精確估計和追蹤
 */
class ICPRefinement {
public:
    struct Pose {
        cv::Mat rotation;        // 3x3 旋轉矩陣
        cv::Mat translation;     // 3x1 平移向量
        float error;             // ICP 配準誤差
        bool valid;              // 姿態是否有效
    };

    ICPRefinement();
    ~ICPRefinement();

    /**
     * 初始化 ICP 精化器
     * @param model_path 頭部 3D 模型路徑（可選）
     * @return 成功返回 true
     */
    bool initialize(const std::string& model_path = "");

    /**
     * 建立參考點雲（初始幀或模板）
     * @param depth_image 深度影像
     * @param face_rect 臉部區域
     */
    void setReferencePointCloud(const cv::Mat& depth_image, const cv::Rect& face_rect);

    /**
     * 使用 ICP 精化頭部姿態
     * @param depth_image 當前深度影像
     * @param face_rect 臉部區域
     * @param initial_pose 初始姿態估計（可選）
     * @return 精化後的姿態
     */
    Pose refineHeadPose(const cv::Mat& depth_image, const cv::Rect& face_rect,
                       const Pose* initial_pose = nullptr);

    /**
     * 使用 ICP 精化眼部 3D 位置
     * @param depth_image 深度影像
     * @param eye_center 眼部中心（2D）
     * @param radius 眼部區域半徑
     * @return 精化後的 3D 位置
     */
    cv::Point3f refineEyePosition(const cv::Mat& depth_image,
                                  const cv::Point2f& eye_center,
                                  float radius);

    /**
     * 設定 ICP 參數
     */
    void setMaxIterations(int max_iter) { max_iterations_ = max_iter; }
    void setConvergenceThreshold(float threshold) { convergence_threshold_ = threshold; }
    void setDistanceThreshold(float threshold) { distance_threshold_ = threshold; }

    /**
     * 獲取上一次 ICP 的配準誤差
     */
    float getLastError() const { return last_error_; }

    /**
     * 重置參考點雲
     */
    void reset();

private:
    /**
     * 從深度影像提取點雲
     * @param step 採樣步長（越大越快但點越少）
     */
    std::vector<cv::Point3f> extractPointCloud(const cv::Mat& depth_image,
                                               const cv::Rect& roi,
                                               int step = 1);

    /**
     * ICP 演算法核心
     */
    bool runICP(const std::vector<cv::Point3f>& source,
               const std::vector<cv::Point3f>& target,
               cv::Mat& rotation, cv::Mat& translation);

    /**
     * 尋找最近點對應
     */
    void findCorrespondences(const std::vector<cv::Point3f>& source,
                            const std::vector<cv::Point3f>& target,
                            std::vector<int>& correspondences);

    /**
     * 計算點雲質心
     */
    cv::Point3f computeCentroid(const std::vector<cv::Point3f>& points);

    /**
     * 估計變換矩陣（SVD）
     */
    bool estimateTransformation(const std::vector<cv::Point3f>& source,
                               const std::vector<cv::Point3f>& target,
                               const std::vector<int>& correspondences,
                               cv::Mat& rotation, cv::Mat& translation);

    /**
     * 應用變換到點雲
     */
    void transformPointCloud(std::vector<cv::Point3f>& points,
                            const cv::Mat& rotation,
                            const cv::Mat& translation);

    /**
     * 計算 RMS 誤差
     */
    float computeRMSError(const std::vector<cv::Point3f>& source,
                         const std::vector<cv::Point3f>& target,
                         const std::vector<int>& correspondences);

    // 參考點雲（第一幀或模板）
    std::vector<cv::Point3f> reference_cloud_;

    // 頭部 3D 模型點（如果有載入）
    std::vector<cv::Point3f> head_model_;

    // ICP 參數
    int max_iterations_;
    float convergence_threshold_;
    float distance_threshold_;

    // 上一次的姿態（用於時間連續性）
    Pose last_pose_;

    // 上一次的配準誤差
    float last_error_;

    bool initialized_;
    bool has_reference_;
};
