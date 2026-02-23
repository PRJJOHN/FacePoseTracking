#include "ICPRefinement.h"
#include <iostream>
#include <limits>

ICPRefinement::ICPRefinement()
    : max_iterations_(50)
    , convergence_threshold_(0.0001f)
    , distance_threshold_(0.05f)  // 5 cm
    , last_error_(0.0f)
    , initialized_(false)
    , has_reference_(false) {
}

ICPRefinement::~ICPRefinement() {
}

bool ICPRefinement::initialize(const std::string& model_path) {
    // TODO: 載入頭部 3D 模型（如果提供）
    if (!model_path.empty()) {
        // 載入模型邏輯（可以是 OBJ, PLY 等格式）
        std::cout << "Loading head model: " << model_path << std::endl;
    }

    // 初始化姿態
    last_pose_.rotation = cv::Mat::eye(3, 3, CV_32F);
    last_pose_.translation = cv::Mat::zeros(3, 1, CV_32F);
    last_pose_.error = 0.0f;
    last_pose_.valid = false;

    initialized_ = true;
    std::cout << "ICP refinement initialized successfully" << std::endl;
    return true;
}

void ICPRefinement::setReferencePointCloud(const cv::Mat& depth_image, const cv::Rect& face_rect) {
    if (depth_image.empty()) {
        return;
    }

    // 提取臉部區域的點雲（使用步長 3 降採樣）
    const int DOWNSAMPLE_STEP = 3;
    reference_cloud_ = extractPointCloud(depth_image, face_rect, DOWNSAMPLE_STEP);

    if (!reference_cloud_.empty()) {
        has_reference_ = true;
        std::cout << "Reference point cloud set, points: " << reference_cloud_.size() << std::endl;
    }
}

ICPRefinement::Pose ICPRefinement::refineHeadPose(const cv::Mat& depth_image,
                                                   const cv::Rect& face_rect,
                                                   const Pose* initial_pose) {
    Pose result;
    result.valid = false;

    if (!initialized_ || depth_image.empty()) {
        return result;
    }

    // 提取當前點雲（使用步長 3 降採樣，減少計算量）
    const int DOWNSAMPLE_STEP = 3;
    std::vector<cv::Point3f> current_cloud = extractPointCloud(depth_image, face_rect, DOWNSAMPLE_STEP);

    if (current_cloud.empty()) {
        return result;
    }

    // 如果沒有參考點雲，使用當前點雲作為參考
    if (!has_reference_) {
        setReferencePointCloud(depth_image, face_rect);
        result.rotation = cv::Mat::eye(3, 3, CV_32F);
        result.translation = cv::Mat::zeros(3, 1, CV_32F);
        result.error = 0.0f;
        result.valid = true;
        last_pose_ = result;
        return result;
    }

    // 初始變換（如果提供）
    cv::Mat rotation, translation;
    if (initial_pose != nullptr) {
        rotation = initial_pose->rotation.clone();
        translation = initial_pose->translation.clone();
    } else if (last_pose_.valid) {
        // 使用上一幀的姿態作為初始估計
        rotation = last_pose_.rotation.clone();
        translation = last_pose_.translation.clone();
    } else {
        rotation = cv::Mat::eye(3, 3, CV_32F);
        translation = cv::Mat::zeros(3, 1, CV_32F);
    }

    // 執行 ICP
    if (runICP(current_cloud, reference_cloud_, rotation, translation)) {
        result.rotation = rotation;
        result.translation = translation;
        result.error = last_error_;
        result.valid = true;
        last_pose_ = result;
    }

    return result;
}

cv::Point3f ICPRefinement::refineEyePosition(const cv::Mat& depth_image,
                                             const cv::Point2f& eye_center,
                                             float radius) {
    cv::Point3f result(0, 0, 0);

    if (depth_image.empty()) {
        return result;
    }

    // 定義眼部區域
    cv::Rect eye_roi(
        static_cast<int>(eye_center.x - radius),
        static_cast<int>(eye_center.y - radius),
        static_cast<int>(radius * 2),
        static_cast<int>(radius * 2)
    );

    // 確保 ROI 在影像範圍內
    eye_roi &= cv::Rect(0, 0, depth_image.cols, depth_image.rows);

    // 提取眼部點雲
    std::vector<cv::Point3f> eye_cloud = extractPointCloud(depth_image, eye_roi);

    if (eye_cloud.empty()) {
        return result;
    }

    // 計算質心作為精化後的 3D 位置
    result = computeCentroid(eye_cloud);

    return result;
}

void ICPRefinement::reset() {
    reference_cloud_.clear();
    has_reference_ = false;
    last_pose_.valid = false;
    last_error_ = 0.0f;
}

std::vector<cv::Point3f> ICPRefinement::extractPointCloud(const cv::Mat& depth_image,
                                                          const cv::Rect& roi,
                                                          int step) {
    std::vector<cv::Point3f> cloud;

    if (depth_image.empty() || depth_image.type() != CV_16UC1) {
        return cloud;
    }

    // 確保 ROI 在影像範圍內
    cv::Rect valid_roi = roi & cv::Rect(0, 0, depth_image.cols, depth_image.rows);

    // RealSense D415 相機內參（近似值，實際應從相機獲取）
    const float fx = 615.0f;  // 焦距 x
    const float fy = 615.0f;  // 焦距 y
    const float cx = depth_image.cols / 2.0f;  // 光軸中心 x
    const float cy = depth_image.rows / 2.0f;  // 光軸中心 y

    // 提取點雲（使用步長降採樣）
    for (int y = valid_roi.y; y < valid_roi.y + valid_roi.height; y += step) {
        const uint16_t* row = depth_image.ptr<uint16_t>(y);
        for (int x = valid_roi.x; x < valid_roi.x + valid_roi.width; x += step) {
            uint16_t depth_value = row[x];

            // 深度值為 0 表示無效
            if (depth_value == 0) {
                continue;
            }

            // 轉換為公尺
            float z = depth_value * 0.001f;

            // 跳過過遠或過近的點
            if (z < 0.3f || z > 1.5f) {
                continue;
            }

            // 2D → 3D 投影
            float px = (x - cx) * z / fx;
            float py = (y - cy) * z / fy;

            cloud.push_back(cv::Point3f(px, py, z));
        }
    }

    return cloud;
}

bool ICPRefinement::runICP(const std::vector<cv::Point3f>& source,
                          const std::vector<cv::Point3f>& target,
                          cv::Mat& rotation, cv::Mat& translation) {
    if (source.empty() || target.empty()) {
        return false;
    }

    // 複製源點雲（會被變換）
    std::vector<cv::Point3f> transformed_source = source;

    float prev_error = std::numeric_limits<float>::max();

    for (int iter = 0; iter < max_iterations_; iter++) {
        // 1. 尋找最近點對應
        std::vector<int> correspondences;
        findCorrespondences(transformed_source, target, correspondences);

        // 2. 估計變換
        cv::Mat delta_rotation, delta_translation;
        if (!estimateTransformation(transformed_source, target, correspondences,
                                   delta_rotation, delta_translation)) {
            return false;
        }

        // 3. 應用變換
        transformPointCloud(transformed_source, delta_rotation, delta_translation);

        // 4. 更新累積變換
        rotation = delta_rotation * rotation;
        translation = delta_rotation * translation + delta_translation;

        // 5. 計算誤差
        float error = computeRMSError(transformed_source, target, correspondences);

        // 6. 檢查收斂
        if (std::abs(prev_error - error) < convergence_threshold_) {
            last_error_ = error;
            return true;
        }

        prev_error = error;
    }

    last_error_ = prev_error;
    return true;  // 達到最大迭代次數
}

void ICPRefinement::findCorrespondences(const std::vector<cv::Point3f>& source,
                                       const std::vector<cv::Point3f>& target,
                                       std::vector<int>& correspondences) {
    correspondences.resize(source.size());

    for (size_t i = 0; i < source.size(); i++) {
        float min_dist = std::numeric_limits<float>::max();
        int min_idx = -1;

        // 暴力搜索最近點（可優化為 KD-Tree）
        for (size_t j = 0; j < target.size(); j++) {
            float dist = cv::norm(source[i] - target[j]);

            if (dist < min_dist && dist < distance_threshold_) {
                min_dist = dist;
                min_idx = j;
            }
        }

        correspondences[i] = min_idx;
    }
}

cv::Point3f ICPRefinement::computeCentroid(const std::vector<cv::Point3f>& points) {
    cv::Point3f centroid(0, 0, 0);

    if (points.empty()) {
        return centroid;
    }

    for (const auto& p : points) {
        centroid += p;
    }

    centroid *= (1.0f / points.size());
    return centroid;
}

bool ICPRefinement::estimateTransformation(const std::vector<cv::Point3f>& source,
                                          const std::vector<cv::Point3f>& target,
                                          const std::vector<int>& correspondences,
                                          cv::Mat& rotation, cv::Mat& translation) {
    // 收集有效對應點
    std::vector<cv::Point3f> src_points, tgt_points;

    for (size_t i = 0; i < correspondences.size(); i++) {
        if (correspondences[i] >= 0) {
            src_points.push_back(source[i]);
            tgt_points.push_back(target[correspondences[i]]);
        }
    }

    if (src_points.size() < 3) {
        return false;
    }

    // 計算質心
    cv::Point3f src_centroid = computeCentroid(src_points);
    cv::Point3f tgt_centroid = computeCentroid(tgt_points);

    // 去中心化
    std::vector<cv::Point3f> src_centered, tgt_centered;
    for (size_t i = 0; i < src_points.size(); i++) {
        src_centered.push_back(src_points[i] - src_centroid);
        tgt_centered.push_back(tgt_points[i] - tgt_centroid);
    }

    // 構建協方差矩陣
    cv::Mat H = cv::Mat::zeros(3, 3, CV_32F);
    for (size_t i = 0; i < src_centered.size(); i++) {
        cv::Mat src_mat = (cv::Mat_<float>(3, 1) << src_centered[i].x, src_centered[i].y, src_centered[i].z);
        cv::Mat tgt_mat = (cv::Mat_<float>(1, 3) << tgt_centered[i].x, tgt_centered[i].y, tgt_centered[i].z);
        H += src_mat * tgt_mat;
    }

    // SVD 分解
    cv::Mat U, S, Vt;
    cv::SVD::compute(H, S, U, Vt);

    // 計算旋轉矩陣
    rotation = Vt.t() * U.t();

    // 確保是右手系（det(R) = 1）
    if (cv::determinant(rotation) < 0) {
        Vt.row(2) *= -1;
        rotation = Vt.t() * U.t();
    }

    // 計算平移向量
    cv::Mat src_centroid_mat = (cv::Mat_<float>(3, 1) << src_centroid.x, src_centroid.y, src_centroid.z);
    cv::Mat tgt_centroid_mat = (cv::Mat_<float>(3, 1) << tgt_centroid.x, tgt_centroid.y, tgt_centroid.z);
    translation = tgt_centroid_mat - rotation * src_centroid_mat;

    return true;
}

void ICPRefinement::transformPointCloud(std::vector<cv::Point3f>& points,
                                       const cv::Mat& rotation,
                                       const cv::Mat& translation) {
    for (auto& p : points) {
        cv::Mat point = (cv::Mat_<float>(3, 1) << p.x, p.y, p.z);
        cv::Mat transformed = rotation * point + translation;

        p.x = transformed.at<float>(0);
        p.y = transformed.at<float>(1);
        p.z = transformed.at<float>(2);
    }
}

float ICPRefinement::computeRMSError(const std::vector<cv::Point3f>& source,
                                    const std::vector<cv::Point3f>& target,
                                    const std::vector<int>& correspondences) {
    float sum_squared_error = 0.0f;
    int valid_count = 0;

    for (size_t i = 0; i < correspondences.size(); i++) {
        if (correspondences[i] >= 0) {
            float dist = cv::norm(source[i] - target[correspondences[i]]);
            sum_squared_error += dist * dist;
            valid_count++;
        }
    }

    if (valid_count == 0) {
        return 0.0f;
    }

    return std::sqrt(sum_squared_error / valid_count);
}
