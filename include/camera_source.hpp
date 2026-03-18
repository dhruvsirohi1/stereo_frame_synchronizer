#pragma once

#include "frame.hpp"

#include <atomic>
#include <filesystem>
#include <functional>
#include <string>
#include <thread>

// CameraSource simulates a real-time camera stream by reading PNG images from
// a directory, filtering by camera side, and streaming them in timestamp order.
// Each image is delivered to the provided callback on a dedicated thread.
class CameraSource {
public:
    using FrameCallback = std::function<void(Frame)>;      // called once per loaded frame
    using DoneCallback  = std::function<void(CameraSide)>; // called when all frames are sent

    // `side`      : which camera (LEFT or RIGHT) this source represents
    // `input_dir` : directory containing the raw PNG frames
    // `on_frame`  : callback invoked (on this source's thread) for each new frame
    // `on_done`   : callback invoked once after the last frame has been delivered
    CameraSource(CameraSide side,
                 const std::string& input_dir,
                 FrameCallback on_frame,
                 DoneCallback on_done);

    // Spawn the streaming thread; returns immediately.
    void start();

    // Block until the streaming thread finishes.
    void join();

    // Returns true after the last frame has been delivered and on_done has been called.
    bool done() const { return done_.load(); }

private:
    // Thread entry point: discovers, sorts, loads and delivers frames, then signals done.
    void run();

    // Parse a Frame's metadata from the filename and load its pixel data from disk.
    static Frame load_frame(const std::filesystem::path& filepath);

    CameraSide        side_;        // LEFT or RIGHT
    std::string       input_dir_;   // path to the directory of input images
    FrameCallback     on_frame_;    // downstream frame consumer
    DoneCallback      on_done_;     // notifies the synchronizer that this source is exhausted
    std::thread       thread_;      // the dedicated streaming thread
    std::atomic<bool> done_{false}; // set to true after on_done_ is invoked
};
