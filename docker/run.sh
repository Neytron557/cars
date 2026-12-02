#!/usr/bin/env bash
# Creates (or restarts) the project container `huseyn-llm`.
#
# Base image: the official Google Colab runtime image, which is already present
# on this server. Using it means (a) the code runs in the same environment the
# graders use, and (b) no new image layers are written to /data1, which is full.
# Everything writable (packages, model cache, temp files) lives on /data2 via the
# bind mount, so the container's own layer stays empty.
set -euo pipefail

NAME=huseyn-llm
IMAGE=us-docker.pkg.dev/colab-images/public/runtime:latest
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
RT=/workspace/.runtime

mkdir -p "$ROOT/.runtime"/{home,pyuser,hf,pip,tmp,mpl} "$ROOT"/{logs,data,results,figures,tools}

if docker container inspect "$NAME" >/dev/null 2>&1; then
    owner=$(docker inspect --format '{{index .Config.Labels "llm.workspace"}}' "$NAME")
    if [[ "$owner" != "$ROOT" ]]; then
        echo "Container $NAME exists but belongs to another workspace ($owner)." >&2
        exit 1
    fi
    docker start "$NAME" >/dev/null
    echo "Started existing container $NAME."
    exit 0
fi

docker run -d --name "$NAME" --init \
    --label "llm.workspace=$ROOT" --label "owner=$(id -un)" \
    --gpus all --shm-size=16g \
    --user "$(id -u):$(id -g)" \
    --mount "type=bind,source=$ROOT,target=/workspace" \
    --workdir /workspace \
    -e NVIDIA_DISABLE_REQUIRE=1 \
    -e USER=huseyn -e LOGNAME=huseyn \
    -e HOME=$RT/home \
    -e PYTHONUSERBASE=$RT/pyuser \
    -e HF_HOME=$RT/hf \
    -e PIP_CACHE_DIR=$RT/pip \
    -e TMPDIR=$RT/tmp \
    -e MPLCONFIGDIR=$RT/mpl \
    -e PYTHONUNBUFFERED=1 -e TOKENIZERS_PARALLELISM=false \
    -e PYTHONPATH=/workspace \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    --entrypoint sleep "$IMAGE" infinity >/dev/null

docker exec "$NAME" bash -c 'export PATH=$PYTHONUSERBASE/bin:$PATH; python3 -m pip install --user -q -r /workspace/requirements.txt'
echo "Created container $NAME. Enter with: docker exec -it $NAME bash"
