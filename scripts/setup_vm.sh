#!/usr/bin/env bash
# Ubuntu 22.04/24.04 VM (>= 4 GB RAM, 30 GB disk): Docker + Jenkins + Kaggle CLI.
# Usage: sudo bash scripts/setup_vm.sh
set -euo pipefail
apt-get update
apt-get install -y ca-certificates curl git python3 python3-venv python3-pip fontconfig

# --- Docker
if ! command -v docker >/dev/null; then curl -fsSL https://get.docker.com | sh; fi

# --- Java + Jenkins (see https://www.jenkins.io/doc/book/installing/linux/ if the key changed)
apt-get install -y openjdk-21-jre || apt-get install -y openjdk-17-jre
if ! command -v jenkins >/dev/null && [ ! -f /usr/share/java/jenkins.war ]; then
  install -d /etc/apt/keyrings
  curl -fsSL https://pkg.jenkins.io/debian-stable/jenkins.io-2023.key -o /etc/apt/keyrings/jenkins-keyring.asc
  echo "deb [signed-by=/etc/apt/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/" \
    > /etc/apt/sources.list.d/jenkins.list
  apt-get update && apt-get install -y jenkins
fi
usermod -aG docker jenkins
usermod -aG docker "${SUDO_USER:-ubuntu}" || true

# --- Kaggle CLI in a venv usable by the jenkins user
python3 -m venv /opt/kaggle-venv
/opt/kaggle-venv/bin/pip install -U pip kaggle
ln -sf /opt/kaggle-venv/bin/kaggle /usr/local/bin/kaggle

# --- 2 GB swap: makes docker build + Jenkins + app comfortable on a 4 GB VM
if ! swapon --show | grep -q /swapfile; then
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

systemctl enable --now jenkins
systemctl restart jenkins
echo
echo "Jenkins:  http://$(curl -s ifconfig.me 2>/dev/null || echo '<public-ip>'):8080"
echo "Initial admin password: $(cat /var/lib/jenkins/secrets/initialAdminPassword 2>/dev/null || echo 'see /var/lib/jenkins/secrets/initialAdminPassword')"
echo "Log out and back in so your user picks up the docker group."
