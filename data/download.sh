#!/usr/bin/env bash
# Download and extract the MSPS dataset into data/raw/MSPS/.
#
# Source: Google Drive mirror listed in the official repository
#   https://github.com/wch313/MSPS-Dataset
# The archival release is on Zenodo (DOI 10.5281/zenodo.21549573); the Google
# Drive mirror is used because Zenodo blocks some automated downloads.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAW_DIR="${SCRIPT_DIR}/raw"
mkdir -p "${RAW_DIR}"

ZIP="${RAW_DIR}/msps.zip"
if [ ! -f "${ZIP}" ]; then
  echo "Downloading MSPS dataset from Google Drive..."
  python -m gdown "https://drive.google.com/uc?id=1X3F0fwZMI4bk8dXYewu9eBVJDeEz6eoY" -O "${ZIP}"
fi

echo "Extracting to ${RAW_DIR}..."
unzip -o -q "${ZIP}" -d "${RAW_DIR}"

echo "Done.  Dataset is at ${RAW_DIR}/MSPS"
echo "  train/images: $(ls ${RAW_DIR}/MSPS/train/images | wc -l) images"
echo "  test/images:  $(ls ${RAW_DIR}/MSPS/test/images  | wc -l) images"
