#include "aggregator.hpp"
#include "camera_source.hpp"
#include "frame_synchronizer.hpp"
#include "processing_stage.hpp"

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/core.hpp>

#include <chrono>
#include <string>
#include <thread>

// ---------------------------------------------------------------------------
// StereoPublisher
// ---------------------------------------------------------------------------
// Integrates the full stereo pipeline and publishes downsampled pairs on:
//   /stereo/left/image_raw
//   /stereo/right/image_raw
//
// Build (inside a colcon workspace with this package and the main include/src):
//   colcon build --packages-select stereo_publisher
//
// Run:
//   ros2 run stereo_publisher stereo_publisher_node --ros-args \
//       -p input_dir:=/data/input -p output_dir:=/data/output
// ---------------------------------------------------------------------------

class StereoPublisherNode : public rclcpp::Node {
public:
    StereoPublisherNode() : Node("stereo_publisher") {
        // Parameters
        this->declare_parameter<std::string>("input_dir",   "/data/input");
        this->declare_parameter<std::string>("output_dir",  "/data/output");
        this->declare_parameter<int>("num_workers", 4);

        input_dir_  = this->get_parameter("input_dir").as_string();
        output_dir_ = this->get_parameter("output_dir").as_string();
        const unsigned num_workers =
            static_cast<unsigned>(this->get_parameter("num_workers").as_int());

        // Publishers
        left_pub_  = this->create_publisher<sensor_msgs::msg::Image>(
            "/stereo/left/image_raw",  10);
        right_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
            "/stereo/right/image_raw", 10);

        RCLCPP_INFO(this->get_logger(), "Starting stereo pipeline: %s -> %s",
                    input_dir_.c_str(), output_dir_.c_str());

        // Wire pipeline
        aggregator_ = std::make_unique<Aggregator>(output_dir_);

        processing_ = std::make_unique<ProcessingStage>(
            [this](MatchedPair pair) {
                publish_pair(pair);
                aggregator_->push(std::move(pair));
            },
            num_workers);

        sync_ = std::make_unique<FrameSynchronizer>(
            [this](MatchedPair pair) { processing_->push(std::move(pair)); });

        left_cam_ = std::make_unique<CameraSource>(
            CameraSide::LEFT, input_dir_,
            [this](Frame f) { sync_->push_frame(std::move(f)); },
            [this](CameraSide s) { sync_->signal_done(s); });

        right_cam_ = std::make_unique<CameraSource>(
            CameraSide::RIGHT, input_dir_,
            [this](Frame f) { sync_->push_frame(std::move(f)); },
            [this](CameraSide s) { sync_->signal_done(s); });

        // Start all stages
        aggregator_->start();
        processing_->start();
        sync_->start();
        left_cam_->start();
        right_cam_->start();

        // Wait for completion in a detached thread so the node stays spin-able
        pipeline_thread_ = std::thread([this]() {
            left_cam_->join();
            right_cam_->join();
            sync_->join();
            processing_->close();
            processing_->join();
            aggregator_->close();
            aggregator_->join();
            RCLCPP_INFO(this->get_logger(), "Pipeline complete");
        });
    }

    ~StereoPublisherNode() {
        if (pipeline_thread_.joinable()) pipeline_thread_.join();
    }

private:
    void publish_pair(const MatchedPair& pair) {
        auto now = this->get_clock()->now();

        auto make_msg = [&](const Frame& frame) {
            cv::Mat mat(frame.height, frame.width, CV_8UC1,
                        const_cast<uint8_t*>(frame.data.data()));
            auto msg = cv_bridge::CvImage(std_msgs::msg::Header(), "mono8", mat)
                           .toImageMsg();
            msg->header.stamp    = now;
            msg->header.frame_id = "stereo_frame";
            return msg;
        };

        left_pub_->publish(*make_msg(pair.left));
        right_pub_->publish(*make_msg(pair.right));
        std::this_thread::sleep_for(std::chrono::seconds(1));

        RCLCPP_DEBUG(this->get_logger(), "Published pair seq=%lu", pair.sequence_id);
    }

    std::string input_dir_;
    std::string output_dir_;

    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr left_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr right_pub_;

    std::unique_ptr<Aggregator>        aggregator_;
    std::unique_ptr<ProcessingStage>   processing_;
    std::unique_ptr<FrameSynchronizer> sync_;
    std::unique_ptr<CameraSource>      left_cam_;
    std::unique_ptr<CameraSource>      right_cam_;
    std::thread                        pipeline_thread_;
};

// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<StereoPublisherNode>());
    rclcpp::shutdown();
    return 0;
}
