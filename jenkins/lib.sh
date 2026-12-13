#!/usr/bin/env bash
# Shared helpers for jenkins/build.sh and scripts/bootstrap.sh
# shellcheck disable=SC1091
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO_ROOT/jenkins/pipeline.env"
[ -d "${KAGGLE_VENV:-/nonexistent}/bin" ] && export PATH="$KAGGLE_VENV/bin:$PATH"

KERNEL_REF="$KAGGLE_USER/$KERNEL_SLUG"
BATCH_REF="$KAGGLE_USER/$BATCH_SLUG"
CKPT_REF="$KAGGLE_USER/$CKPT_SLUG"
IMAGE="$DOCKERHUB_USER/$DOCKER_REPO"

ts()  { date '+%H:%M:%S'; }
say() { echo "[$(ts)] $*"; }
json_get() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"; }

write_dataset_meta() {   # dir id title
  python3 - "$1" "$2" "$3" <<'PY'
import json, sys
d, ref, title = sys.argv[1:]
json.dump({"title": title, "id": ref, "licenses": [{"name": "CC0-1.0"}]},
          open(f"{d}/dataset-metadata.json", "w"), indent=2)
PY
}

wait_dataset_ready() {   # ref [timeout_s]
  local ref="$1" limit="${2:-900}" start; start=$(date +%s)
  sleep 10
  while true; do
    local st; st=$(kaggle datasets status "$ref" 2>&1 | tail -n1 | tr '[:upper:]' '[:lower:]')
    say "dataset $ref status: $st"
    case "$st" in *ready*) return 0 ;; *error*|*fail*) say "dataset processing failed"; return 1 ;; esac
    if (( $(date +%s) - start > limit )); then say "timeout waiting for dataset $ref"; return 1; fi
    sleep 15
  done
}

accelerator_args() {
  if kaggle kernels push --help 2>&1 | grep -q -- '--accelerator'; then
    echo "--accelerator $KAGGLE_ACCELERATOR"
  else
    say "WARNING: this kaggle CLI has no --accelerator option; upgrade with: pip install -U kaggle" >&2
  fi
}

push_kernel() {
  local args; args=$(accelerator_args)
  say "kaggle kernels push -p $REPO_ROOT/kaggle/ $args"
  # shellcheck disable=SC2086
  kaggle kernels push -p "$REPO_ROOT/kaggle/" $args
  KERNEL_PUSHED_AT=$(date +%s)
}

# Polls `kaggle kernels status` until the NEW run finishes.
# * Right after a push the CLI can still report the previous run's final state,
#   so a final state only counts once we have seen queued/running (or after 3 min).
# * The 40-minute limit counts RUNNING time only. Time spent waiting in Kaggle's
#   GPU queue does not count, but queue + run together are capped at
#   KERNEL_MAX_TOTAL_MIN so the build always ends inside the grader's 60 minutes.
wait_kernel() {          # run_timeout_minutes
  local run_limit=$(( $1 * 60 )) total_limit=$(( ${KERNEL_MAX_TOTAL_MIN:-52} * 60 ))
  local start seen=0 run_start=0; start=$(date +%s)
  sleep 20
  while true; do
    local raw st now el run_el=0; raw=$(kaggle kernels status "$KERNEL_REF" 2>&1 | tail -n1)
    st=$(echo "$raw" | tr '[:upper:]' '[:lower:]'); now=$(date +%s); el=$(( now - start ))
    case "$st" in
      *running*) seen=1; (( run_start == 0 )) && run_start=$now ;;
      *queued*)  seen=1 ;;
    esac
    (( run_start > 0 )) && run_el=$(( now - run_start ))
    say "kernel status (total ${el}s, running ${run_el}s): $raw"
    case "$st" in
      *complete*) if (( seen || el > 180 )); then return 0; fi ;;
      *error*|*cancel*) if (( seen || el > 180 )); then return 1; fi ;;
    esac
    if (( run_el > run_limit )); then say "kernel ran longer than $1 minutes"; return 2; fi
    if (( el > total_limit )); then
      say "kernel not finished after ${KERNEL_MAX_TOTAL_MIN:-52} minutes in total (queue + run)"; return 2
    fi
    sleep 30
  done
}

download_outputs() {     # outdir
  rm -rf "$1"; mkdir -p "$1"
  kaggle kernels output "$KERNEL_REF" -p "$1"
  ls -la "$1"
  local logf; logf=$(ls "$1"/*.log 2>/dev/null | head -n1 || true)
  if [ -n "$logf" ]; then
    echo "------------- Kaggle kernel log (tail) -------------"
    python3 - "$logf" <<'PY' || tail -n 60 "$logf"
import json, sys
try:
    lines = [e.get("data", "") for e in json.load(open(sys.argv[1]))]
    print("".join(lines)[-6000:])
except Exception:
    print(open(sys.argv[1]).read()[-6000:])
PY
    echo "-----------------------------------------------------"
  fi
}

upload_checkpoint() {    # artifacts_dir message
  local d; d=$(mktemp -d)
  cp "$1/model.pt" "$1/metrics.json" "$d/"
  write_dataset_meta "$d" "$CKPT_REF" "FA23-BCS-139 food101 checkpoint"
  kaggle datasets version -p "$d" -m "$2"
  wait_dataset_ready "$CKPT_REF" 1200
  rm -rf "$d"
}

docker_build_push() {    # tag
  say "docker build $IMAGE:$1"
  docker build -t "$IMAGE:$1" -t "$IMAGE:latest" "$REPO_ROOT"
  echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
  docker push "$IMAGE:$1"
  docker push "$IMAGE:latest"
  docker logout >/dev/null 2>&1 || true
}

replace_container() {    # tag
  docker rm -f "$CONTAINER_NAME" 2>/dev/null || true
  docker run -d --name "$CONTAINER_NAME" --restart always -p "$APP_PORT:8000" "$IMAGE:$1"
  for _ in $(seq 1 60); do
    if curl -fsS --max-time 5 "$APP_URL/accuracy" >/dev/null 2>&1; then
      say "app is up: $(curl -fsS "$APP_URL/accuracy")"; return 0
    fi
    sleep 3
  done
  say "app did not come up"; docker logs --tail 50 "$CONTAINER_NAME" || true; return 1
}
