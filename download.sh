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
        # Download privately and publish only a successful HTTP transfer; incomplete
        # files must not make a later Make invocation skip the download.
        tmp="$(mktemp "$MODELS_DIR/.${FILE}.XXXXXX")"
        if curl --fail --location "$BASE_URL/$FILE" -o "$tmp"; then
            mv -f "$tmp" "$DST"
        else
            rm -f "$tmp"
            exit 1
        fi
    fi
done
