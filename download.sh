#!/usr/bin/env bash
# Changed vs upstream: use portable `#!/usr/bin/env bash` instead of hardcoded
# `/bin/bash` (for NixOS/non-FHS environments) and ensure a trailing newline.
set -e

MODELS_DIR="$(dirname "$0")/models"
mkdir -p "$MODELS_DIR"

BASE_URL="https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K"

for FILE in stories260K.bin tok512.bin; do
    DST="$MODELS_DIR/$FILE"
    if [ -f "$DST" ]; then
        echo "Already exists: $DST"
    else
        curl -L "$BASE_URL/$FILE" -o "$DST"
    fi
done
