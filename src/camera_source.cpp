#include "camera_source.hpp"

#include <algorithm>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <chrono>
#include <random>

#include <opencv2/imgcodecs.hpp>

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

CameraSource::CameraSource(CameraSide side,
                           const std::string& input_dir,
                           FrameCallback on_frame,
                           DoneCallback on_done)
    : side_(side),
      input_dir_(input_dir),
      on_frame_(std::move(on_frame)),
      on_done_(std::move(on_done)) {}

// Spawn the dedicated streaming thread.
void CameraSource::start() {
    thread_ = std::thread(&CameraSource::run, this);
}

// Wait for the streaming thread to finish.
void CameraSource::join() {
    if (thread_.joinable()) thread_.join();
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Parse key-value pairs from a filename like:
//   utc-1755048523093_width-942_height-489_camera-left.png
// Each token is separated by '_'; within a token the first '-' separates key from value.
static std::map<std::string, std::string> parse_kv(const std::string& stem) {
    std::map<std::string, std::string> kv;
    std::stringstream ss(stem);
    std::string token;
    while (std::getline(ss, token, '_')) {
        auto dash = token.find('-');
        if (dash != std::string::npos) {
            kv[token.substr(0, dash)] = token.substr(dash + 1);
        }
    }
    return kv;
}

// Extract the UTC millisecond timestamp from a filename (strips the extension first).
static int64_t extract_timestamp(const std::string& filename) {
    auto kv = parse_kv(filename.substr(0, filename.rfind('.')));
    auto it = kv.find("utc");
    return (it != kv.end()) ? std::stoll(it->second) : 0;
}

// ---------------------------------------------------------------------------
// Frame loading
// ---------------------------------------------------------------------------

// Build a Frame from a PNG file: parse metadata from the filename then load pixels.
Frame CameraSource::load_frame(const fs::path& filepath) {
    Frame frame;
    frame.filename = filepath.filename().string();

    auto kv = parse_kv(filepath.stem().string()); // key-value pairs from the filename stem

    frame.timestamp_ms = std::stoll(kv.at("utc"));
    frame.width        = std::stoi(kv.at("width"));
    frame.height       = std::stoi(kv.at("height"));
    frame.side = (kv.at("camera") == "left") ? CameraSide::LEFT : CameraSide::RIGHT;

    cv::Mat img = cv::imread(filepath.string(), cv::IMREAD_GRAYSCALE);
    if (img.empty()) {
        throw std::runtime_error("Failed to load image: " + filepath.string());
    }

    // Verify dimensions match filename metadata
    if (img.cols != frame.width || img.rows != frame.height) {
        std::cerr << "[CameraSource] WARNING: image size mismatch for "
                  << frame.filename << ". Using actual: "
                  << img.cols << "x" << img.rows << "\n";
        frame.width  = img.cols;
        frame.height = img.rows;
    }

    frame.data.assign(img.data, img.data + img.total()); // copy flat pixel buffer
    return frame;
}

// ---------------------------------------------------------------------------
// Thread entry point
// ---------------------------------------------------------------------------

// Streaming thread: discover → sort → load → deliver frames, then signal done.
void CameraSource::run() {
    const std::string side_str = (side_ == CameraSide::LEFT) ? "left" : "right";

    // Collect all PNG files for this camera side
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(input_dir_)) {
        if (entry.path().extension() != ".png") continue;
        const std::string fname = entry.path().filename().string();
        if (fname.find("camera-" + side_str) != std::string::npos) {
            files.push_back(entry.path());
        }
    }

    // Sort by timestamp parsed from filename
    std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
        return extract_timestamp(a.filename().string()) <
               extract_timestamp(b.filename().string());
    });

    std::cout << "[CameraSource-" << side_str << "] Streaming "
              << files.size() << " frames\n";

    std::mt19937 rng(std::random_device{}());
    std::uniform_int_distribution<int> jitter(-2, 2); // ±2 ms noise

    for (const auto& filepath : files) {
        try {
            Frame frame = load_frame(filepath);
            on_frame_(std::move(frame));

            // Small delay to simulate realistic inter-frame timing (5 ms ± 2 ms jitter)
            std::this_thread::sleep_for(std::chrono::milliseconds(5 + jitter(rng)));
        } catch (const std::exception& e) {
            std::cerr << "[CameraSource-" << side_str << "] Error loading "
                      << filepath << ": " << e.what() << "\n";
        }
    }

    done_ = true;
    std::cout << "[CameraSource-" << side_str << "] Finished streaming\n";
    on_done_(side_);
}
