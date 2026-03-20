#include "camera_source.hpp"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>

namespace fs = std::filesystem;

CameraSource::CameraSource(CameraSide side,
                           const std::string& input_dir,
                           FrameCallback on_frame,
                           DoneCallback on_done)
    : side_(side),
      input_dir_(input_dir),
      on_frame_(std::move(on_frame)),
      on_done_(std::move(on_done)) {}

void CameraSource::start() {
    thread_ = std::thread(&CameraSource::run, this);
}

void CameraSource::join() {
    if (thread_.joinable()) thread_.join();
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Parse key-value pairs from a filename stem like:
//   utc-1755048523093_camera-left_width-1000_height-1000
// Each token is separated by '_'; the first '-' in each token splits key from value.
static std::map<std::string, std::string> parse_kv(const std::string& stem) {
    std::map<std::string, std::string> kv;
    std::stringstream ss(stem);
    std::string token;
    while (std::getline(ss, token, '_')) {
        const auto dash = token.find('-');
        if (dash != std::string::npos)
            kv[token.substr(0, dash)] = token.substr(dash + 1);
    }
    return kv;
}

// ---------------------------------------------------------------------------
// Frame loading
// ---------------------------------------------------------------------------

// static
Frame CameraSource::load_frame(const fs::path& filepath) {
    Frame frame;
    frame.filename = filepath.filename().string();

    const auto kv = parse_kv(filepath.stem().string());

    frame.timestamp_ms = std::stoll(kv.at("utc"));
    frame.width        = std::stoi(kv.at("width"));
    frame.height       = std::stoi(kv.at("height"));
    frame.side = (kv.at("camera") == "left") ? CameraSide::LEFT : CameraSide::RIGHT;

    cv::Mat img = cv::imread(filepath.string(), cv::IMREAD_GRAYSCALE);
    if (img.empty())
        throw std::runtime_error("Failed to load image: " + filepath.string());

    if (img.cols != frame.width || img.rows != frame.height) {
        std::cerr << "[CameraSource] WARNING: size mismatch in " << frame.filename
                  << " — using actual " << img.cols << "x" << img.rows << "\n";
        frame.width  = img.cols;
        frame.height = img.rows;
    }

    frame.data.assign(img.data, img.data + img.total());
    return frame;
}

// ---------------------------------------------------------------------------
// Thread entry point
// ---------------------------------------------------------------------------

void CameraSource::run() {
    const std::string side_str = (side_ == CameraSide::LEFT) ? "left" : "right";

    // Collect PNG files for this camera side in filesystem order (no sort).
    // The FrameSynchronizer's SortedRingBuffer handles out-of-order arrival.
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(input_dir_)) {
        if (entry.path().extension() != ".png") continue;
        const std::string fname = entry.path().filename().string();
        if (fname.find("camera-" + side_str) != std::string::npos)
            files.push_back(entry.path());
    }

    // Un-Comment these lines to pre-sort the incoming buffer (done to check how many actual pairs there are)
    // std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
    //     return parse_kv(a.stem().string()).at("utc") < parse_kv(b.stem().string()).at("utc");
    // });

    std::cout << "[CameraSource-" << side_str << "] Streaming "
              << files.size() << " frames (timestamp order)\n";

    for (const auto& filepath : files) {
        try {
            on_frame_(load_frame(filepath));
        } catch (const std::exception& e) {
            std::cerr << "[CameraSource-" << side_str << "] Error: " << e.what() << "\n";
        }
    }

    done_ = true;
    std::cout << "[CameraSource-" << side_str << "] Done\n";
    on_done_(side_);
}
