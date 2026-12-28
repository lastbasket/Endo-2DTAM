#!/bin/bash
# Fetch the preprocessed C3VD data that the README links (EndoGSLAM's Google Drive, 3 GB) into <dir>/C3VD.
# Usage: pip install gdown && docker/fetch_data.sh <dir>
set -euo pipefail
dir=${1:?usage: fetch_data.sh <dir>}
mkdir -p "$dir"
gdown -c 1MwpfFKKweM1L3bYY7V4dYzS_IlkFaOUe -O "$dir/C3VD_EndoGSLAM.tar.gz"
tar -xzf "$dir/C3VD_EndoGSLAM.tar.gz" -C "$dir"
ls "$dir"
