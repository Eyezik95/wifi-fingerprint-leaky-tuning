#!/usr/bin/env bash
# Downloads the public datasets into ./data (run from the repository root).
# Sources are public GitHub copies of the official releases; verify checksums against data/CHECKSUMS.md5.
set -euo pipefail
mkdir -p data && cd data
[ -d dnn-based_indoor_localization ] || git clone --depth 1 https://github.com/kyeongsoo/dnn-based_indoor_localization   # UJIIndoorLoc + TUT 2017
[ -d SODIndoorLoc ] || git clone --depth 1 https://github.com/renwudao24/SODIndoorLoc                                   # SODIndoorLoc (official)
[ -d uci_mirror ] || git clone --depth 1 https://github.com/subhash-karthik/Wifi-Localization uci_mirror                # UCI Wireless Indoor Localization
if [ ! -d uts ]; then                                                                                     # UTSIndoorLoc (released with CNNLoc)
  git clone --depth 1 https://github.com/XudongSong/CNNLoc-Access cnnloc_src && mkdir -p uts && cp cnnloc_src/UTSIndoorLoc/UTS_*.csv uts/
fi
md5sum -c ../scripts/CHECKSUMS.md5
