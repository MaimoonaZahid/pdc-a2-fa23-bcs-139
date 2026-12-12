#!/usr/bin/env bash
# One-time: put your Kaggle and Docker Hub usernames into the repo files.
# Usage: bash scripts/configure.sh <kaggle_username> <dockerhub_username>
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: $0 <kaggle_username> <dockerhub_username>"; exit 1; }
cd "$(dirname "$0")/.."
sed -i "s/YOUR_KAGGLE_USERNAME/$1/g" kaggle/kernel-metadata.json jenkins/pipeline.env
sed -i "s/YOUR_DOCKERHUB_USERNAME/$2/g" jenkins/pipeline.env
grep -n "$1\|$2" kaggle/kernel-metadata.json jenkins/pipeline.env
