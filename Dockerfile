FROM ubuntu:24.04 AS runtime


ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        wget \
        build-essential \
        ca-certificates \
        ffmpeg \
        git \
        cmake \
        curl \
    && rm -rf /var/lib/apt/lists/*

RUN git clone https://github.com/nyosegawa/irodori-cpu.git /irodori-cpu
RUN cmake -S /irodori-cpu -B /irodori-cpu/build -DCMAKE_BUILD_TYPE=Release
RUN cmake --build /irodori-cpu/build -j
RUN cp -r /irodori-cpu/build/* /usr/local/bin/
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

COPY pyproject.toml uv.lock /
RUN uv sync --frozen --no-cache --no-install-project
