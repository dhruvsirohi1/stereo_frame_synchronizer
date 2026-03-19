#include "frame_synchronizer.hpp"

FrameSynchronizer::FrameSynchronizer(PairCallback on_pair)
    : on_pair_(std::move(on_pair)) {}

void FrameSynchronizer::start() {
    thread_ = std::thread(&FrameSynchronizer::run, this);
}

void FrameSynchronizer::join() {
    if (thread_.joinable()) thread_.join();
}

void FrameSynchronizer::push_frame(Frame frame) {
    input_queue_.push(std::move(frame));
}

void FrameSynchronizer::signal_done(CameraSide /*side*/) {
    if (done_count_.fetch_add(1) == 1)
        input_queue_.close();
}

void FrameSynchronizer::run() {}

void FrameSynchronizer::try_match_and_evict(bool /*final_pass*/) {}
