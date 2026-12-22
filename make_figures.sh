#!/usr/bin/env bash
# Redraw all figures of the paper from the stored data (under a minute on a laptop).
set -e
cd "$(dirname "$0")"
for folder in fig1_schematic fig2_dmft_validation fig3_corresponding_states fig4_critical_scaling; do
    echo "== $folder"
    python "$folder/plot.py"
done
