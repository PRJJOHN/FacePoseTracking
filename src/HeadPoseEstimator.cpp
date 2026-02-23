#include "HeadPoseEstimator.h"
#include <iostream>

HeadPoseEstimator::HeadPoseEstimator()
    : smoothing_factor_(0.2f)  // 降低至 0.2 以增加平滑度（原本 0.5）
    , frame_counter_(0)
    , detection_interval_(15)  // 增加至 15 幀，更多使用光流追蹤（原本 10）
    , initialized_(false) {
}

HeadPoseEstimator::~HeadPoseEstimator() {
}

void HeadPoseEstimator::initialize(int image_width, int image_height,
                                   const std::string& model_path) {
    // 設定相機內參（基於 RealSense D415 的近似值）
    float focal_length = image_width * 1.0f;  // 近似值
    cv::Point2f center(image_width / 2.0f, image_height / 2.0f);

    camera_matrix_ = (cv::Mat_<double>(3, 3) <<
        focal_length, 0, center.x,
        0, focal_length, center.y,
        0, 0, 1);

    // 假設無畸變
    dist_coeffs_ = cv::Mat::zeros(5, 1, CV_64F);

    // 載入 dlib 臉部檢測器
    face_detector_ = dlib::get_frontal_face_detector();
    std::cout << "dlib face detector loaded" << std::endl;

    // 載入 dlib 形狀預測器（68 點模型）
    try {
        dlib::deserialize(model_path) >> shape_predictor_;
        std::cout << "dlib shape predictor loaded: " << model_path << std::endl;
    }
    catch (const std::exception& e) {
        std::cerr << "Error loading shape predictor: " << e.what() << std::endl;
        std::cerr << "Make sure the model file exists at: " << model_path << std::endl;
        return;
    }

    // 定義標準 3D 臉部模型點（使用 dlib 68 點中的關鍵點）
    // 單位：公尺，基於平均成人臉部尺寸
    // 使用更多的點來提升穩定性
    model_points_3d_.clear();
    model_points_3d_.push_back(cv::Point3f(0.0f, 0.0f, 0.0f));           // 30: 鼻尖
    model_points_3d_.push_back(cv::Point3f(0.0f, -0.065f, -0.05f));      // 8: 下巴中心
    model_points_3d_.push_back(cv::Point3f(-0.045f, 0.065f, -0.03f));    // 36: 左眼左角
    model_points_3d_.push_back(cv::Point3f(0.045f, 0.065f, -0.03f));     // 45: 右眼右角
    model_points_3d_.push_back(cv::Point3f(-0.03f, -0.03f, -0.045f));    // 48: 左嘴角
    model_points_3d_.push_back(cv::Point3f(0.03f, -0.03f, -0.045f));     // 54: 右嘴角
    model_points_3d_.push_back(cv::Point3f(-0.065f, 0.03f, -0.055f));    // 0: 左臉頰
    model_points_3d_.push_back(cv::Point3f(0.065f, 0.03f, -0.055f));     // 16: 右臉頰
    model_points_3d_.push_back(cv::Point3f(0.0f, 0.085f, -0.04f));       // 27: 鼻樑上方
    model_points_3d_.push_back(cv::Point3f(0.0f, -0.05f, 0.01f));        // 33: 鼻尖下方

    last_pose_.valid = false;

    initialized_ = true;
    std::cout << "Head pose estimator initialized with dlib" << std::endl;
}

void HeadPoseEstimator::setCameraMatrix(const cv::Mat& camera_matrix) {
    camera_matrix_ = camera_matrix.clone();
}

void HeadPoseEstimator::setDistCoeffs(const cv::Mat& dist_coeffs) {
    dist_coeffs_ = dist_coeffs.clone();
}

std::vector<cv::Point2f> HeadPoseEstimator::detect68Landmarks(const cv::Mat& rgb_image,
                                                               const cv::Rect& face_rect) {
    std::vector<cv::Point2f> landmarks;

    // 轉換 OpenCV Mat 為 dlib 影像
    dlib::cv_image<dlib::bgr_pixel> dlib_img(rgb_image);

    // 使用 dlib 的臉部檢測器（更穩定）
    std::vector<dlib::rectangle> dlib_faces = face_detector_(dlib_img);

    // 如果沒有檢測到臉部，返回空
    if (dlib_faces.empty()) {
        return landmarks;
    }

    // 使用最大的臉部（最可能是主要目標）
    dlib::rectangle dlib_face = dlib_faces[0];
    for (size_t i = 1; i < dlib_faces.size(); ++i) {
        if (dlib_faces[i].area() > dlib_face.area()) {
            dlib_face = dlib_faces[i];
        }
    }

    // 檢測 68 個關鍵點
    dlib::full_object_detection shape = shape_predictor_(dlib_img, dlib_face);

    // 保存所有 68 個點（用於顯示）
    last_landmarks_.clear();
    for (unsigned int i = 0; i < shape.num_parts(); ++i) {
        dlib::point pt = shape.part(i);
        last_landmarks_.push_back(cv::Point2f(pt.x(), pt.y()));
    }

    // 提取我們需要的關鍵點（對應 3D 模型）
    // dlib 68 點索引（使用更多點提升穩定性）：
    // 30: 鼻尖, 8: 下巴, 36: 左眼左角, 45: 右眼右角
    // 48: 左嘴角, 54: 右嘴角, 0: 左臉頰, 16: 右臉頰
    // 27: 鼻樑上方, 33: 鼻尖下方
    std::vector<int> indices = {30, 8, 36, 45, 48, 54, 0, 16, 27, 33};

    for (int idx : indices) {
        dlib::point pt = shape.part(idx);
        landmarks.push_back(cv::Point2f(pt.x(), pt.y()));
    }

    return landmarks;
}

void HeadPoseEstimator::refine2DLandmarks(std::vector<cv::Point2f>& landmarks,
                                          const cv::Mat& depth_image) {
    if (depth_image.empty()) {
        return;
    }

    // 使用深度信息微調關鍵點位置（可選的增強）
    // 目前先保持簡單，不做精化
}

HeadPoseEstimator::Pose HeadPoseEstimator::estimatePose(const cv::Mat& rgb_image,
                                                         const cv::Mat& depth_image) {
    Pose result;
    result.valid = false;

    if (!initialized_ || rgb_image.empty()) {
        return result;
    }

    frame_counter_++;
    bool should_detect = (frame_counter_ % detection_interval_ == 0) || last_landmarks_.empty();

    std::vector<cv::Point2f> current_landmarks;

    if (should_detect) {
        // 執行完整檢測（慢但準確）
        dlib::cv_image<dlib::bgr_pixel> dlib_img(rgb_image);
        std::vector<dlib::rectangle> faces = face_detector_(dlib_img);

        if (faces.empty()) {
            return result;
        }

        // 使用最大的臉部
        dlib::rectangle face = faces[0];
        for (size_t i = 1; i < faces.size(); ++i) {
            if (faces[i].area() > face.area()) {
                face = faces[i];
            }
        }

        // 檢測 68 個關鍵點
        dlib::full_object_detection shape = shape_predictor_(dlib_img, face);

        // 保存所有 68 個點
        last_landmarks_.clear();
        for (unsigned int i = 0; i < shape.num_parts(); ++i) {
            dlib::point pt = shape.part(i);
            last_landmarks_.push_back(cv::Point2f(pt.x(), pt.y()));
        }

        current_landmarks = last_landmarks_;

        // 保存當前幀用於光流追蹤
        cv::cvtColor(rgb_image, last_gray_frame_, cv::COLOR_BGR2GRAY);
    } else {
        // 使用光流追蹤（快）
        if (!last_gray_frame_.empty() && !last_landmarks_.empty()) {
            cv::Mat current_gray;
            cv::cvtColor(rgb_image, current_gray, cv::COLOR_BGR2GRAY);

            std::vector<uchar> status;
            std::vector<float> err;
            cv::calcOpticalFlowPyrLK(
                last_gray_frame_,
                current_gray,
                last_landmarks_,
                current_landmarks,
                status,
                err,
                cv::Size(21, 21),
                3
            );

            // 更新成功追蹤的點
            std::vector<cv::Point2f> valid_landmarks;
            for (size_t i = 0; i < current_landmarks.size(); ++i) {
                if (status[i]) {
                    valid_landmarks.push_back(current_landmarks[i]);
                } else if (i < last_landmarks_.size()) {
                    valid_landmarks.push_back(last_landmarks_[i]);
                }
            }

            current_landmarks = valid_landmarks;
            last_landmarks_ = current_landmarks;
            last_gray_frame_ = current_gray;
        } else {
            // 沒有上一幀數據，強制重新檢測
            frame_counter_ = detection_interval_;
            return estimatePose(rgb_image, depth_image);
        }
    }

    // 提取用於 PnP 的關鍵點
    std::vector<cv::Point2f> image_points;
    std::vector<int> indices = {30, 8, 36, 45, 48, 54, 0, 16, 27, 33};
    for (int idx : indices) {
        if (idx < current_landmarks.size()) {
            image_points.push_back(current_landmarks[idx]);
        }
    }

    if (image_points.size() < 6) {
        return result;
    }

    // 執行 PnP 求解
    return solvePnPInternal(image_points, depth_image);
}

HeadPoseEstimator::Pose HeadPoseEstimator::estimatePoseWithRect(const cv::Rect& face_rect,
                                                                 const cv::Mat& rgb_image,
                                                                 const cv::Mat& depth_image) {
    // 使用 detect68Landmarks（會自動用 dlib 檢測臉部）
    std::vector<cv::Point2f> image_points = detect68Landmarks(rgb_image, face_rect);

    if (image_points.empty()) {
        Pose result;
        result.valid = false;
        return result;
    }

    return solvePnPInternal(image_points, depth_image);
}

HeadPoseEstimator::Pose HeadPoseEstimator::solvePnPInternal(const std::vector<cv::Point2f>& image_points,
                                                             const cv::Mat& depth_image) {
    Pose result;
    result.valid = false;

    if (!initialized_ || image_points.empty()) {
        return result;
    }

    // 1. 可選：使用深度精化
    std::vector<cv::Point2f> refined_points = image_points;
    refine2DLandmarks(refined_points, depth_image);

    // 2. 使用 PnP 求解姿態
    cv::Mat rvec, tvec;

    // 使用上一幀的姿態作為初始估計（如果有的話）
    bool use_extrinsic_guess = last_pose_.valid;
    if (use_extrinsic_guess) {
        rvec = last_pose_.rvec.clone();
        tvec = last_pose_.tvec.clone();
    }

    // 使用 EPNP 方法（更穩定，適合多點）
    bool success = cv::solvePnP(
        model_points_3d_,
        refined_points,
        camera_matrix_,
        dist_coeffs_,
        rvec,
        tvec,
        use_extrinsic_guess,
        cv::SOLVEPNP_EPNP  // 改用 EPNP，對多點更穩定
    );

    // 如果 EPNP 失敗，嘗試 ITERATIVE
    if (!success) {
        success = cv::solvePnP(
            model_points_3d_,
            refined_points,
            camera_matrix_,
            dist_coeffs_,
            rvec,
            tvec,
            false,
            cv::SOLVEPNP_ITERATIVE
        );
    }

    if (!success) {
        return result;
    }

    // 4. 轉換旋轉向量為旋轉矩陣
    cv::Mat rotation;
    cv::Rodrigues(rvec, rotation);

    // 5. 填充結果
    result.rotation = rotation;
    result.translation = tvec;
    result.rvec = rvec;
    result.tvec = tvec;
    result.valid = true;

    // 6. 平滑處理
    smoothPose(result);

    // 7. 保存為上一幀
    last_pose_ = result;

    return result;
}

void HeadPoseEstimator::smoothPose(Pose& pose) {
    if (!last_pose_.valid) {
        // 第一幀，不做平滑
        return;
    }

    // 對旋轉向量和平移向量進行指數移動平均
    pose.rvec = smoothing_factor_ * pose.rvec + (1.0f - smoothing_factor_) * last_pose_.rvec;
    pose.tvec = smoothing_factor_ * pose.tvec + (1.0f - smoothing_factor_) * last_pose_.tvec;

    // 重新計算旋轉矩陣
    cv::Rodrigues(pose.rvec, pose.rotation);
    pose.translation = pose.tvec;
}
