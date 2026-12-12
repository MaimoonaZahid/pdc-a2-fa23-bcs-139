#!/usr/bin/env bash
# Jenkins Freestyle "Execute shell" step:   bash jenkins/build.sh
# Needs (Jenkins Credentials -> Build Environment bindings):
#   KAGGLE_USERNAME / KAGGLE_KEY        (Username with password: kaggle-api)
#   DOCKERHUB_USER  / DOCKERHUB_TOKEN   (Username with password: dockerhub)
set -euo pipefail
cd "$(dirname "$0")/.."
DH_USER_FROM_CRED="${DOCKERHUB_USER:-}"
source jenkins/lib.sh
[ -n "$DH_USER_FROM_CRED" ] && DOCKERHUB_USER="$DH_USER_FROM_CRED" && IMAGE="$DOCKERHUB_USER/$DOCKER_REPO"
: "${KAGGLE_USERNAME:?missing Kaggle credentials}" "${KAGGLE_KEY:?missing Kaggle credentials}"
: "${DOCKERHUB_TOKEN:?missing Docker Hub token}"
BUILD_NUMBER="${BUILD_NUMBER:-0}"
T0=$(date +%s)
say "Build #$BUILD_NUMBER  commit $(git rev-parse --short HEAD)  ($(git log -1 --pretty=%s))"

# ---------------------------------------------------------------- 1. find the batch
if ! git rev-parse -q --verify HEAD~1 >/dev/null; then
  say "No parent commit - nothing to compare. Stopping."; exit 0
fi
BATCH_FILE=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '\.csv$' | tail -n1 || true)
if [ -z "$BATCH_FILE" ]; then
  say "No data batch added/changed in the latest commit - nothing to do."; exit 0
fi
BATCH_NAME=$(basename "$BATCH_FILE" .csv)
say "New batch: $BATCH_FILE ($(($(wc -l < "$BATCH_FILE") - 1)) rows) -> $BATCH_NAME"

# upload it as a new version of the private batch dataset
STAGE=$(mktemp -d)
cp "$BATCH_FILE" "$STAGE/"
printf '{"build_number": %s, "batch": "%s", "commit": "%s"}\n' \
  "$BUILD_NUMBER" "$BATCH_NAME" "$(git rev-parse HEAD)" > "$STAGE/build_info.json"
write_dataset_meta "$STAGE" "$BATCH_REF" "FA23-BCS-139 food101 data batches"
kaggle datasets version -p "$STAGE" -m "$BATCH_NAME (jenkins build $BUILD_NUMBER)"
wait_dataset_ready "$BATCH_REF"
rm -rf "$STAGE"

# ------------------------------------------------------------ 2. retrain on Kaggle
push_kernel
# ------------------------------------------------------------ 3. poll (40 min limit)
if ! wait_kernel "$KERNEL_TIMEOUT_MIN"; then
  download_outputs out_failed || true
  say "Kaggle run failed or timed out"; exit 1
fi
KAGGLE_MIN=$(( ($(date +%s) - KERNEL_PUSHED_AT) / 60 ))
# ------------------------------------------------------------ 4. download outputs
download_outputs artifacts
test -s artifacts/model.pt
test -s artifacts/metrics.json
OUT_BUILD=$(json_get artifacts/metrics.json jenkins_build)
if [ "$OUT_BUILD" != "$BUILD_NUMBER" ]; then
  say "metrics.json belongs to build $OUT_BUILD, not $BUILD_NUMBER (stale output)"; exit 1
fi

# ------------------------------------------------------------ 5. gate
NEW_ACC=$(json_get artifacts/metrics.json accuracy)
CUR_ACC=$(curl -fsS --max-time 10 "$APP_URL/accuracy" 2>/dev/null \
          | python3 -c 'import json,sys; print(json.load(sys.stdin)["accuracy"])' 2>/dev/null || echo 0)
say "Kaggle retrain wall time: ${KAGGLE_MIN} min"
say "Gate: new accuracy = $NEW_ACC | running app accuracy = $CUR_ACC"

if python3 -c "import sys; sys.exit(0 if float('$NEW_ACC') > float('$CUR_ACC') else 1)"; then
  TAG="build-$BUILD_NUMBER"
  docker_build_push "$TAG"
  replace_container "$TAG"
  SERVED=$(curl -fsS "$APP_URL/accuracy" | python3 -c 'import json,sys; print(json.load(sys.stdin)["model_version"])')
  [ "$SERVED" = "$TAG" ] || { say "running app reports $SERVED, expected $TAG"; exit 1; }
  upload_checkpoint artifacts "checkpoint $TAG ($BATCH_NAME, acc $NEW_ACC)"
  docker image prune -f >/dev/null 2>&1 || true
  say "Total build time: $(( ($(date +%s) - T0) / 60 )) min"
  echo "model deployed"
else
  say "New model is not better ($NEW_ACC <= $CUR_ACC). Nothing deployed."
  say "Total build time: $(( ($(date +%s) - T0) / 60 )) min"
  echo "model rejected"
fi
