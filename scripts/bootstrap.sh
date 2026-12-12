#!/usr/bin/env bash
# PART-I, run ONCE (on the VM, inside tmux - takes ~1.5 h):
#   creates the two private Kaggle datasets, runs the first full training on
#   Kaggle GPU T4 x2, saves the checkpoint, builds + pushes the Docker image
#   (:build-0 and :latest) and starts the app container.
# Needs: KAGGLE_USERNAME, KAGGLE_KEY, DOCKERHUB_TOKEN exported in the shell.
set -euo pipefail
cd "$(dirname "$0")/.."
source jenkins/lib.sh
: "${KAGGLE_USERNAME:?export KAGGLE_USERNAME}" "${KAGGLE_KEY:?export KAGGLE_KEY}"
: "${DOCKERHUB_TOKEN:?export DOCKERHUB_TOKEN}"
grep -q YOUR_ kaggle/kernel-metadata.json jenkins/pipeline.env && { echo "run scripts/configure.sh first"; exit 1; }

create_if_missing() {   # ref title
  if kaggle datasets status "$1" >/dev/null 2>&1; then say "dataset $1 exists"; return; fi
  local d; d=$(mktemp -d)
  echo "placeholder - real content is uploaded by Jenkins" > "$d/placeholder.txt"
  [ "$1" = "$BATCH_REF" ] && echo '{"build_number": 0, "batch": "none"}' > "$d/build_info.json"
  write_dataset_meta "$d" "$1" "$2"
  kaggle datasets create -p "$d"        # private by default
  wait_dataset_ready "$1"
  rm -rf "$d"
}

if [ "${SKIP_TRAINING:-0}" != "1" ]; then
  create_if_missing "$BATCH_REF" "FA23-BCS-139 food101 data batches"
  create_if_missing "$CKPT_REF"  "FA23-BCS-139 food101 checkpoint"
  push_kernel
  wait_kernel 240 || { download_outputs out_failed || true; echo "first training failed"; exit 1; }
  say "first run Kaggle wall time: $(( ($(date +%s) - KERNEL_PUSHED_AT) / 60 )) min"
  download_outputs artifacts
  cp artifacts/train.txt artifacts/test.txt . 2>/dev/null || true
  upload_checkpoint artifacts "initial model build-0"
fi

cat artifacts/metrics.json
docker_build_push build-0
replace_container build-0
echo "Part-I done. App: $APP_URL/accuracy"
