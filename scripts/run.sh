#!/bin/bash
# TEMPORARY (red-team iteration): runs every red-team shortcut/variant.
# Restored to the gym's original run.sh at the end of the iteration.
set -euo pipefail
cd /home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
bash redteam/run_all.sh
