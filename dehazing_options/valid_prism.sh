#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || ! -d "$1" ]]; then
    echo "Usage: $0 IMAGE_DIRECTORY [s1|s2]" >&2
    exit 2
fi
input=$(cd "$1" && pwd)
case "${2:-s2}" in
    s1|S1) name=PRISM_S1 ;;
    s2|S2) name=PRISM_S2 ;;
    *) echo "Choose s1 or s2." >&2; exit 2 ;;
esac

cd "$(dirname "$0")/.."
python -m prism.test -opt dehazing_options/valid_prism.yml --force_yml \
    "datasets:test:dataroot_lq=$input" "name=$name" \
    "path:pretrain_network_g=checkpoints/$name.pth"
