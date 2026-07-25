# Agent worker image.
#
# Deliberately provider-agnostic and Cloud-agnostic: the only LiveKit-specific
# configuration is the three LIVEKIT_* env vars, so the same image runs against
# LiveKit Cloud or a self-hosted livekit-server.
FROM python:3.11-slim-bookworm

# Debian rather than Alpine: onnxruntime (Silero VAD, turn detector) needs glibc.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml ./
COPY src/ ./src/
# The mock reservation API is a test fixture, co-hosted in the deployed demo so
# the worker has a backend to call. LUMA_API_BASE repoints it at a real service.
COPY mock_api/ ./mock_api/

RUN pip install --no-cache-dir -e ".[demo]"

# Bake the VAD and turn-detector weights into the image. Downloading these at
# container start would put a cold-start penalty inside the first caller's turn.
#
# HF_HOME must live under /app rather than the default /root/.cache: this step
# runs as root but the container runs as uid 10001, which cannot read /root.
# Without this the weights are silently re-downloaded during the first call.
ENV HF_HOME=/app/.cache/huggingface
RUN python src/agent.py download-files

# Don't run as root. This also takes ownership of the model cache above.
RUN useradd --create-home --uid 10001 agent && chown -R agent:agent /app
USER agent

# The worker holds an outbound websocket to LiveKit; it does not accept inbound
# traffic. This port is the health/metrics endpoint the framework exposes.
EXPOSE 8081

ENTRYPOINT ["python", "src/agent.py"]
CMD ["start"]
