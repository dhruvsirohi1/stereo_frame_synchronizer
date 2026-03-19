#include "processing_stage.hpp"

ProcessingStage::ProcessingStage(OutputCallback on_output,
                                 int num_workers,
                                 int strip_count)
    : on_output_(std::move(on_output)),
      num_workers_(num_workers),
      strip_count_(strip_count) {}

void ProcessingStage::start() {
    workers_.reserve(num_workers_);
    for (int i = 0; i < num_workers_; ++i)
        workers_.emplace_back(&ProcessingStage::worker_run, this);
}

void ProcessingStage::join() {
    for (auto& t : workers_)
        if (t.joinable()) t.join();
}

void ProcessingStage::close() {
    work_queue_.close();
}

void ProcessingStage::push(MatchedPair /*pair*/) {}

// static
void ProcessingStage::downsample_rows(
    const uint8_t* /*src*/, uint8_t* /*dst*/,
    int /*src_w*/, int /*dst_w*/, int /*dst_h*/,
    int /*row_start*/, int /*row_end*/) {}

void ProcessingStage::worker_run() {
    std::function<void()> task;
    while (work_queue_.pop(task)) task();
}
