#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <cv_bridge/cv_bridge.h>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

// ---------------------------------------------------------------------------
// Camera intrinsics parsed from calibration.txt
// ---------------------------------------------------------------------------
struct CameraIntrinsics {
    double fx{0}, fy{0}, cx{0}, cy{0};
    // No distortion coefficients in provided calibration
};

// calibration.txt format (key: value per line):
//   fx: 464.16595458984375
//   fy: 464.1434326171875
//   cx: 252.4407958984375
//   cy: 235.52586364746094
CameraIntrinsics load_calibration(const std::string& path) {
    CameraIntrinsics intr;
    std::ifstream file(path);
    if (!file.is_open())
        throw std::runtime_error("Cannot open calibration file: " + path);

    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = line.substr(0, colon);
        double val = std::stod(line.substr(colon + 1));
        if      (key == "fx") intr.fx = val;
        else if (key == "fy") intr.fy = val;
        else if (key == "cx") intr.cx = val;
        else if (key == "cy") intr.cy = val;
    }
    return intr;
}

// ---------------------------------------------------------------------------
// Project XYZRGB point cloud onto a 2D image using pinhole model.
//
// Projection:  u = fx * X/Z + cx
//              v = fy * Y/Z + cy
//
// Points behind the camera (Z ≤ 0) are skipped.
// When multiple points project to the same pixel, the closest (smallest Z) wins.
// ---------------------------------------------------------------------------
cv::Mat project_to_image(
    const pcl::PointCloud<pcl::PointXYZRGB>& cloud,
    const CameraIntrinsics& intr,
    int img_w, int img_h)
{
    // Use BGRA for easy OpenCV handling; alpha channel unused
    cv::Mat image(img_h, img_w, CV_8UC3, cv::Scalar(0, 0, 0));
    // Depth buffer to resolve occlusions
    cv::Mat depth_buf(img_h, img_w, CV_64FC1,
                      cv::Scalar(std::numeric_limits<double>::infinity()));

    for (const auto& pt : cloud.points) {
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
            continue;
        if (pt.z <= 0.0) continue;

        int u = static_cast<int>(std::round(intr.fx * pt.x / pt.z + intr.cx));
        int v = static_cast<int>(std::round(intr.fy * pt.y / pt.z + intr.cy));

        if (u < 0 || u >= img_w || v < 0 || v >= img_h) continue;

        // Depth test — keep the nearest point per pixel
        double& d = depth_buf.at<double>(v, u);
        if (pt.z < d) {
            d = pt.z;
            image.at<cv::Vec3b>(v, u) = cv::Vec3b(pt.b, pt.g, pt.r);
        }
    }
    return image;
}

// ---------------------------------------------------------------------------
// ROS2 Node
// ---------------------------------------------------------------------------
class PointCloudProjectorNode : public rclcpp::Node {
public:
    PointCloudProjectorNode() : Node("pointcloud_projector") {
        this->declare_parameter<std::string>("pcd_file",   "/data/Color3D_SGBM_example.pcd");
        this->declare_parameter<std::string>("calib_file", "/data/calibration.txt");
        this->declare_parameter<int>("image_width",  942);
        this->declare_parameter<int>("image_height", 489);
        this->declare_parameter<std::string>("frame_id", "camera");

        const std::string pcd_file   = this->get_parameter("pcd_file").as_string();
        const std::string calib_file = this->get_parameter("calib_file").as_string();
        const int img_w    = this->get_parameter("image_width").as_int();
        const int img_h    = this->get_parameter("image_height").as_int();
        const std::string frame_id = this->get_parameter("frame_id").as_string();

        // Publishers
        image_pub_  = this->create_publisher<sensor_msgs::msg::Image>(
            "/projected/image_color", 10);
        caminfo_pub_ = this->create_publisher<sensor_msgs::msg::CameraInfo>(
            "/projected/camera_info", 10);

        // Load calibration
        CameraIntrinsics intr = load_calibration(calib_file);
        RCLCPP_INFO(this->get_logger(),
                    "Calibration: fx=%.4f fy=%.4f cx=%.4f cy=%.4f",
                    intr.fx, intr.fy, intr.cx, intr.cy);

        // Load point cloud
        pcl::PointCloud<pcl::PointXYZRGB> cloud;
        if (pcl::io::loadPCDFile<pcl::PointXYZRGB>(pcd_file, cloud) < 0)
            throw std::runtime_error("Failed to load PCD: " + pcd_file);
        RCLCPP_INFO(this->get_logger(), "Loaded %zu points from %s",
                    cloud.size(), pcd_file.c_str());

        // Project to 2D
        cv::Mat projected = project_to_image(cloud, intr, img_w, img_h);

        // Consistent timestamp + frame_id for both messages
        auto stamp = this->get_clock()->now();

        // Build Image message
        auto img_msg = cv_bridge::CvImage(
            std_msgs::msg::Header(), "bgr8", projected).toImageMsg();
        img_msg->header.stamp    = stamp;
        img_msg->header.frame_id = frame_id;

        // Build CameraInfo message
        auto ci_msg = std::make_unique<sensor_msgs::msg::CameraInfo>();
        ci_msg->header.stamp    = stamp;
        ci_msg->header.frame_id = frame_id;
        ci_msg->width  = static_cast<uint32_t>(img_w);
        ci_msg->height = static_cast<uint32_t>(img_h);
        ci_msg->distortion_model = "plumb_bob";
        // K = [fx 0 cx; 0 fy cy; 0 0 1]
        ci_msg->k = {intr.fx, 0.0, intr.cx,
                     0.0, intr.fy, intr.cy,
                     0.0, 0.0, 1.0};
        // No distortion
        ci_msg->d = {0.0, 0.0, 0.0, 0.0, 0.0};
        // R = identity
        ci_msg->r = {1.0, 0.0, 0.0,
                     0.0, 1.0, 0.0,
                     0.0, 0.0, 1.0};
        // P = [fx 0 cx 0; 0 fy cy 0; 0 0 1 0]
        ci_msg->p = {intr.fx, 0.0, intr.cx, 0.0,
                     0.0, intr.fy, intr.cy, 0.0,
                     0.0, 0.0, 1.0, 0.0};

        // Publish once; use a timer to keep republishing at 1 Hz for Foxglove/RViz
        timer_ = this->create_wall_timer(
            std::chrono::seconds(1),
            [this, img_msg = std::move(img_msg), ci_msg = std::move(ci_msg)]() mutable {
                auto now = this->get_clock()->now();
                img_msg->header.stamp  = now;
                ci_msg->header.stamp   = now;
                image_pub_->publish(*img_msg);
                caminfo_pub_->publish(*ci_msg);
                RCLCPP_INFO_ONCE(this->get_logger(), "Publishing projected image + camera_info");
            });
    }

private:
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr      image_pub_;
    rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr caminfo_pub_;
    rclcpp::TimerBase::SharedPtr                               timer_;
};

// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<PointCloudProjectorNode>());
    rclcpp::shutdown();
    return 0;
}
