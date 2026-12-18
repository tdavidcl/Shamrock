#!/usr/bin/env bash
# Frozen dust COALA coagulation: CFL scan, then the convergence plot.
#
# Run from the build directory (the one holding ./shamenv_do and ./shamrock):
#   ../examples/paper_scripts/shamrock_coala_coag/run_cfl_convergence.sh
#
# Outputs go to _to_trash/coala_frozen_box_* in the build directory.

set -euo pipefail

# non-interactive matplotlib backend (save figures, no window)
export MPLBACKEND=Agg

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -x ./shamenv_do ]; then
    echo "error: ./shamenv_do not found, run this script from the build directory" >&2
    exit 1
fi

# CFL scan, then the convergence plot
for f in 1 0.5 0.25; do
    FORCE_RUN=1 NSIDE=16 NDUST=20 CFL_FACTOR=$f ./shamenv_do ./shamrock --sycl-cfg 0:0 --loglevel 1 \
        --rscript "$SCRIPT_DIR/run_coala_frozen_box.py"
done
NSIDE=16 NDUST=20 python3 "$SCRIPT_DIR/plot_coala_frozen_box_cfl_convergence.py"
