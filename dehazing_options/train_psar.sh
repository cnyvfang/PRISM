#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

nproc=${NPROC_PER_NODE:-8}
options=dehazing_options/train_psar.yml
if [[ "$nproc" == 1 ]]; then
    python -m prism.train -opt "$options" "$@"
else
    python -m torch.distributed.run --standalone --nproc_per_node="$nproc" \
        --module prism.train -opt "$options" --launcher pytorch "$@"
fi
