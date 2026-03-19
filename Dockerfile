# ---------------------------------------------------------------------------
# Stage 1 — Builder
# ---------------------------------------------------------------------------
FROM ubuntu:22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

# git + ca-certificates are required by CMake FetchContent (downloads GTest).
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
        ca-certificates \
        libopencv-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY CMakeLists.txt .
COPY include/        include/
COPY src/            src/
COPY tests/          tests/

# Configure (FetchContent pulls GTest here) then build the pipeline binary.
RUN cmake -B build -DCMAKE_BUILD_TYPE=Release && \
    cmake --build build --target stereo_pipeline -j$(nproc)

# ---------------------------------------------------------------------------
# Stage 2 — Runtime
# ---------------------------------------------------------------------------
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

# libopencv-imgcodecs4.5d pulls in core and imgproc as hard dependencies.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libopencv-imgcodecs4.5d \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /app/build/stereo_pipeline /app/stereo_pipeline

# Create default mount points for input/output volumes.
RUN mkdir -p /data/input /data/output

# Usage:
#   docker build -t stereo_pipeline .
#
#   docker run --rm \
#     -v /host/input:/data/input \
#     -v /host/output:/data/output \
#     stereo_pipeline [num_workers] [strip_count]
#
# Pass absolute paths if overriding the defaults:
#   docker run --rm \
#     -v /host/input:/data/input \
#     -v /host/output:/data/output \
#     stereo_pipeline /data/input /data/output 8 8
ENTRYPOINT ["/app/stereo_pipeline"]
CMD ["/data/input", "/data/output"]
