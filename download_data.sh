#!/usr/bin/env bash
# Download the real data used by the experiments into data/ (not committed).
#   KiDS DR4 tile KIDS_20.4_-34.1, r band: image (1.5 GB) and source catalogue (74 MB)
#   Five 3CR radio maps from the Atlas of DRAGNs (about 2 MB in total)
# Usage: bash download_data.sh            (from the repository root)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/kids data/dragns

echo "3CR radio maps (Atlas of DRAGNs)..."
for s in 3C401 3C295 3C438 3C452 3C76P1; do
  curl -sfL "https://www.jb.man.ac.uk/atlas/fits/$s.gz" | gunzip > "data/dragns/${s/P/.}.fits"
done
ls -l data/dragns

echo "KiDS DR4 source catalogue..."
wget -c -P data/kids http://ds.astro.rug.astro-wise.org:8000/KiDS_DR4.0_20.4_-34.1_r_src.fits

echo "KiDS DR4 r-band image (1.5 GB; the server can be slow)..."
wget -c -P data/kids http://ds.astro.rug.astro-wise.org:8000/KiDS_DR4.0_20.4_-34.1_r_sci.fits

echo "Done. Next: python run.py --experiment validate, then the experiments listed in README.md."
