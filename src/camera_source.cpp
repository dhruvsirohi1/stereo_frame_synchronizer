#include "camera_source.hpp"

#include <filesystem>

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

// static
Frame CameraSource::load_frame(const fs::path& /*filepath*/) {
    return {};
}

void CameraSource::run() {
    done_ = true;
    on_done_(side_);
}