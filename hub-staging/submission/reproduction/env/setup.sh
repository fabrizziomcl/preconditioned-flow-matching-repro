#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ref=3ab9852d5f4db4f7ed1321dd0d370d3ef75abcc6
repo="${PFM_UPSTREAM:-$PWD/.upstream}"
if ! [[ -d "$repo/.git" ]]; then
  git clone https://github.com/ahxmeds/preconditioned-flow-matching "$repo"
fi
git -C "$repo" checkout --detach "$ref"
if [[ -n "$(git -C "$repo" status --porcelain --untracked-files=no)" ]]; then
  echo 'Tracked edits to upstream checkout; refusing to execute' >&2
  exit 2
fi
if [[ "${PFM_SKIP_PIP:-0}" != 1 ]]; then
  if [[ "${PFM_CPU_WHEELS:-0}" == 1 ]]; then
    python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0' 'torchvision==0.23.0'
  fi
  python -m pip install -r env/requirements.txt
fi
# Runtime imports the verified checkout directly. No third-party source tree
# is embedded in the reproduction zip.
