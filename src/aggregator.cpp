#include "aggregator.hpp"

#include <filesystem>

namespace fs = std::filesystem;

Aggregator::Aggregator(const std::string& output_dir)
    : output_dir_(output_dir) {
    fs::create_directories(output_dir_);
}

void Aggregator::start() {
    thread_ = std::thread(&Aggregator::run, this);
}

void Aggregator::join() {
    if (thread_.joinable()) thread_.join();
}

void Aggregator::push(MatchedPair pair) {
    input_queue_.push(std::move(pair));
}

void Aggregator::close() {
    input_queue_.close();
}

// static
std::string Aggregator::make_output_filename(
    int64_t /*ts_left*/, int64_t /*ts_right*/,
    CameraSide /*side*/, int /*width*/, int /*height*/) {
    return {};
}

void Aggregator::write_pair(const MatchedPair& /*pair*/) {}

void Aggregator::run() {
    MatchedPair pair;
    while (input_queue_.pop(pair)) {}
}
