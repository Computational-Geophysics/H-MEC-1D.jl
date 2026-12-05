#!/bin/bash
# usage (from the repository root): revision_analysis/run_case.sh NAME [VAR=value ...]
# runs src/h_mec_1D.jl with the given environment switches and writes to $HMEC_RUNS/NAME (default runs/NAME)
name=$1; shift
d=$(pwd)/${HMEC_RUNS:-runs}/$name; mkdir -p $d
{ echo "name: $name"; echo "start: $(date -u +%FT%TZ)"; echo "commit: $(git rev-parse --short HEAD) dirty=$(git status --porcelain src | wc -l)"; echo "julia: $(julia -v)"; echo "env: $*"; } > $d/meta.txt
env HMEC_RESULTS=$d "$@" julia --project=. src/h_mec_1D.jl > $d/log.txt 2>&1
echo "exit: $? end: $(date -u +%FT%TZ)" >> $d/meta.txt
