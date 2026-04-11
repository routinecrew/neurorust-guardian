#!/usr/bin/env bash
# Download YuNet face detection model from OpenCV Zoo (MIT license)
set -euo pipefail

MODELS_DIR="$(cd "$(dirname "$0")/.." && pwd)/models"
YUNET_URL="https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
YUNET_PATH="${MODELS_DIR}/face_detection_yunet_2023mar.onnx"

mkdir -p "${MODELS_DIR}"

if [ -f "${YUNET_PATH}" ]; then
    echo "YuNet model already exists: ${YUNET_PATH}"
    exit 0
fi

echo "Downloading YuNet face detection model..."
curl -L -o "${YUNET_PATH}" "${YUNET_URL}"

FILE_SIZE=$(wc -c < "${YUNET_PATH}" | tr -d ' ')
if [ "${FILE_SIZE}" -lt 100000 ]; then
    echo "ERROR: Downloaded file too small (${FILE_SIZE} bytes). Download may have failed."
    rm -f "${YUNET_PATH}"
    exit 1
fi

echo "Model downloaded: ${YUNET_PATH} (${FILE_SIZE} bytes)"
