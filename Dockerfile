# ---------------------------------------------------------------------------
# Stage 1 — Builder
# ---------------------------------------------------------------------------
FROM ubuntu:22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        libopencv-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy project files
COPY CMakeLists.txt .
COPY include/        include/
COPY src/            src/
COPY tests/          tests/

# Build
RUN cmake -B build -DCMAKE_BUILD_TYPE=Release && \
    cmake --build build --parallel "$(nproc)"

# ---------------------------------------------------------------------------
# Stage 2 — Runtime
# ---------------------------------------------------------------------------
FROM ubuntu:22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        libopencv-core4.5d \
        libopencv-imgcodecs4.5d \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /app/build/stereo_pipeline /app/stereo_pipeline

# Default directories (override with -v mounts at runtime)
RUN mkdir -p /data/input /data/output

# Pass all docker run arguments directly to the binary.
# Usage:
#   docker run --rm \
#     -v /host/input:/data/input \
#     -v /host/output:/data/output \
#     stereo_pipeline /data/input /data/output [num_workers] [strip_count]
ENTRYPOINT ["/app/stereo_pipeline"]
CMD ["/data/input", "/data/output"]
