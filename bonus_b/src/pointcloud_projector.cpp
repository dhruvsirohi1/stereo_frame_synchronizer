#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <cv_bridge/cv_bridge.h>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

// ---------------------------------------------------------------------------
// Camera intrinsics parsed from calibration.txt
// ---------------------------------------------------------------------------
struct CameraIntrinsics {
    double fx{0}, fy{0}, cx{0}, cy{0};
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

    std::set<std::string> found;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = line.substr(0, colon);
        double val = std::stod(line.substr(colon + 1));
        if      (key == "fx") { intr.fx = val; found.insert("fx"); }
        else if (key == "fy") { intr.fy = val; found.insert("fy"); }
        else if (key == "cx") { intr.cx = val; found.insert("cx"); }
        else if (key == "cy") { intr.cy = val; found.insert("cy"); }
    }

    // Validate all required keys were present
    for (const auto& k : {"fx", "fy", "cx", "cy"}) {
        if (!found.count(k))
            throw std::runtime_error(
                std::string("Calibration file missing required key: ") + k);
    }
    if (intr.fx <= 0.0 || intr.fy <= 0.0)
        throw std::runtime_error("Calibration: fx and fy must be positive");

    return intr;
}

// ---------------------------------------------------------------------------
// Camera extrinsics — transform from world/point-cloud frame to camera frame.
//
// Default: identity (translation = 0, rotation = 0) — assumes the point cloud
// is already expressed in the camera frame.
//
// If the point cloud lives in a different frame, supply tx/ty/tz (metres) and
// roll/pitch/yaw (radians) via ROS2 parameters.  The rotation convention is
// ZYX Euler (yaw applied first, then pitch, then roll).
// ---------------------------------------------------------------------------
struct CameraExtrinsics {
    double tx{0}, ty{0}, tz{0};      // translation
    double roll{0}, pitch{0}, yaw{0}; // ZYX Euler angles (radians)

    // Build the 3x3 rotation matrix R = Rz(yaw) * Ry(pitch) * Rx(roll).
    // Stored row-major: R[row][col].
    std::array<std::array<double, 3>, 3> rotation_matrix() const {
        const double cr = std::cos(roll),  sr = std::sin(roll);
        const double cp = std::cos(pitch), sp = std::sin(pitch);
        const double cy = std::cos(yaw),   sy = std::sin(yaw);

        return {{
            { cy*cp,  cy*sp*sr - sy*cr,  cy*sp*cr + sy*sr },
            { sy*cp,  sy*sp*sr + cy*cr,  sy*sp*cr - cy*sr },
            { -sp,    cp*sr,             cp*cr            }
        }};
    }

    bool is_identity() const {
        return tx == 0 && ty == 0 && tz == 0 &&
               roll == 0 && pitch == 0 && yaw == 0;
    }
};

// ---------------------------------------------------------------------------
// Project XYZRGB point cloud onto a 2D image using pinhole model.
//
// Each point is first transformed from the world frame into the camera frame
// via the extrinsic transform (identity by default), then projected:
//
//   [X', Y', Z'] = R * [X, Y, Z]^T + [tx, ty, tz]^T
//   u = fx * X' / Z' + cx
//   v = fy * Y' / Z' + cy
//
// Points behind the camera (Z' ≤ 0) and points outside the image bounds are
// skipped.  When multiple points map to the same pixel, the closest (smallest
// Z') wins (depth buffer).
// ---------------------------------------------------------------------------
cv::Mat project_to_image(
    const pcl::PointCloud<pcl::PointXYZRGB>& cloud,
    const CameraIntrinsics& intr,
    const CameraExtrinsics& extr,
    int img_w, int img_h)
{
    cv::Mat image(img_h, img_w, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat depth_buf(img_h, img_w, CV_64FC1,
                      cv::Scalar(std::numeric_limits<double>::infinity()));

    const auto R          = extr.rotation_matrix();
    const bool is_identity = extr.is_identity();

    for (const auto& pt : cloud.points) {
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
            continue;

        // Apply extrinsic transform (skipped when identity to avoid redundant math)
        double X, Y, Z;
        if (is_identity) {
            X = pt.x; Y = pt.y; Z = pt.z;
        } else {
            X = R[0][0]*pt.x + R[0][1]*pt.y + R[0][2]*pt.z + extr.tx;
            Y = R[1][0]*pt.x + R[1][1]*pt.y + R[1][2]*pt.z + extr.ty;
            Z = R[2][0]*pt.x + R[2][1]*pt.y + R[2][2]*pt.z + extr.tz;
        }

        if (Z <= 0.0) continue;

        const int u = static_cast<int>(std::round(intr.fx * X / Z + intr.cx));
        const int v = static_cast<int>(std::round(intr.fy * Y / Z + intr.cy));

        if (u < 0 || u >= img_w || v < 0 || v >= img_h) continue;

        double& d = depth_buf.at<double>(v, u);
        if (Z < d) {
            d = Z;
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
        // Intrinsic source
        this->declare_parameter<std::string>("pcd_file",   "/data/Color3D_SGBM_example.pcd");
        this->declare_parameter<std::string>("calib_file", "/data/calibration.txt");
        this->declare_parameter<int>("image_width",  942);
        this->declare_parameter<int>("image_height", 489);
        this->declare_parameter<std::string>("frame_id", "camera");

        // Extrinsic parameters — default identity (point cloud in camera frame).
        // Override if the point cloud is expressed in a different coordinate frame.
        this->declare_parameter<double>("tx",    0.0);
        this->declare_parameter<double>("ty",    0.0);
        this->declare_parameter<double>("tz",    0.0);
        this->declare_parameter<double>("roll",  0.0);
        this->declare_parameter<double>("pitch", 0.0);
        this->declare_parameter<double>("yaw",   0.0);

        const std::string pcd_file   = this->get_parameter("pcd_file").as_string();
        const std::string calib_file = this->get_parameter("calib_file").as_string();
        const int img_w    = this->get_parameter("image_width").as_int();
        const int img_h    = this->get_parameter("image_height").as_int();
        const std::string frame_id = this->get_parameter("frame_id").as_string();

        CameraExtrinsics extr;
        extr.tx    = this->get_parameter("tx").as_double();
        extr.ty    = this->get_parameter("ty").as_double();
        extr.tz    = this->get_parameter("tz").as_double();
        extr.roll  = this->get_parameter("roll").as_double();
        extr.pitch = this->get_parameter("pitch").as_double();
        extr.yaw   = this->get_parameter("yaw").as_double();

        // Publishers
        image_pub_   = this->create_publisher<sensor_msgs::msg::Image>(
            "/projected/image_color", 10);
        caminfo_pub_ = this->create_publisher<sensor_msgs::msg::CameraInfo>(
            "/projected/camera_info", 10);

        // Load and validate calibration
        CameraIntrinsics intr = load_calibration(calib_file);
        RCLCPP_INFO(this->get_logger(),
                    "Calibration: fx=%.4f fy=%.4f cx=%.4f cy=%.4f",
                    intr.fx, intr.fy, intr.cx, intr.cy);

        if (extr.is_identity()) {
            RCLCPP_INFO(this->get_logger(),
                        "Extrinsics: identity (point cloud assumed in camera frame)");
        } else {
            RCLCPP_INFO(this->get_logger(),
                        "Extrinsics: t=[%.3f %.3f %.3f] rpy=[%.3f %.3f %.3f]",
                        extr.tx, extr.ty, extr.tz, extr.roll, extr.pitch, extr.yaw);
        }

        // Load point cloud
        pcl::PointCloud<pcl::PointXYZRGB> cloud;
        if (pcl::io::loadPCDFile<pcl::PointXYZRGB>(pcd_file, cloud) < 0)
            throw std::runtime_error("Failed to load PCD: " + pcd_file);
        RCLCPP_INFO(this->get_logger(), "Loaded %zu points from %s",
                    cloud.size(), pcd_file.c_str());

        // Project once at startup. The result is static — the point cloud and
        // calibration do not change at runtime. The timer below republishes the
        // same image at 1 Hz so Foxglove Studio and RViz2 receive a continuous
        // stream without requiring a latched publisher.
        cv::Mat projected = project_to_image(cloud, intr, extr, img_w, img_h);

        auto stamp = this->get_clock()->now();

        // Build Image message
        auto img_msg = cv_bridge::CvImage(
            std_msgs::msg::Header(), "bgr8", projected).toImageMsg();
        img_msg->header.stamp    = stamp;
        img_msg->header.frame_id = frame_id;

        // Build CameraInfo message
        auto ci_msg = std::make_shared<sensor_msgs::msg::CameraInfo>();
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
        // R = identity (rectification not applicable for monocular projection)
        ci_msg->r = {1.0, 0.0, 0.0,
                     0.0, 1.0, 0.0,
                     0.0, 0.0, 1.0};
        // P = [fx 0 cx tx; 0 fy cy ty; 0 0 1 0]
        // tx/ty columns encode the extrinsic translation for stereo; zero when identity.
        ci_msg->p = {intr.fx, 0.0, intr.cx, extr.tx,
                     0.0, intr.fy, intr.cy, extr.ty,
                     0.0, 0.0, 1.0, 0.0};

        // Store messages as members so the timer lambda stays non-mutable
        // (rclcpp Humble's function_traits rejects mutable lambdas).
        img_msg_  = std::move(img_msg);
        ci_msg_   = std::move(ci_msg);

        // Republish the same projected image at 1 Hz with an updated timestamp.
        // Foxglove Studio and RViz2 require a live stream; without this they show
        // the topic as stale after the first message.
        timer_ = this->create_wall_timer(
            std::chrono::seconds(1),
            [this]() {
                auto now = this->get_clock()->now();
                img_msg_->header.stamp = now;
                ci_msg_->header.stamp  = now;
                image_pub_->publish(*img_msg_);
                caminfo_pub_->publish(*ci_msg_);
                RCLCPP_INFO_ONCE(this->get_logger(),
                                 "Publishing projected image + camera_info at 1 Hz");
            });
    }

private:
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr      image_pub_;
    rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr caminfo_pub_;
    rclcpp::TimerBase::SharedPtr                               timer_;
    sensor_msgs::msg::Image::SharedPtr                         img_msg_;
    sensor_msgs::msg::CameraInfo::SharedPtr                    ci_msg_;
};

// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<PointCloudProjectorNode>());
    rclcpp::shutdown();
    return 0;
}
