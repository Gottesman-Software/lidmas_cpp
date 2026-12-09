#!/bin/sh
# Builds the browser engine (lidmas_engine.js + lidmas_engine.wasm) with Emscripten.
# Needs the Stim and PyMatching sources that the native LIDMAS_WITH_PYMATCHING build
# fetches; point DEPS at that build's _deps directory.
#   DEPS=../../../build-mpi/_deps ./build.sh
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
DEPS=${DEPS:-$ROOT/build-mpi/_deps}
STIM=$DEPS/stim-src
PM=$DEPS/pymatching_src-src/src
OBJ=${OBJ:-$HERE/.build}
mkdir -p "$OBJ"
# -include iterator: PyMatching v2.2.2 uses std::back_inserter without including <iterator>
FLAGS="-O2 -std=c++20 -fexceptions -DNDEBUG -fno-strict-aliasing -include iterator"

PM_SRC="sparse_blossom/driver/io.cc sparse_blossom/driver/mwpm_decoding.cc sparse_blossom/driver/user_graph.cc
sparse_blossom/flooder/graph.cc sparse_blossom/flooder/detector_node.cc sparse_blossom/flooder/graph_fill_region.cc
sparse_blossom/flooder/match.cc sparse_blossom/flooder/graph_flooder.cc
sparse_blossom/flooder_matcher_interop/compressed_edge.cc sparse_blossom/flooder_matcher_interop/region_edge.cc
sparse_blossom/flooder_matcher_interop/mwpm_event.cc sparse_blossom/matcher/alternating_tree.cc
sparse_blossom/matcher/mwpm.cc sparse_blossom/tracker/flood_check_event.cc sparse_blossom/search/search_graph.cc
sparse_blossom/search/search_detector_node.cc sparse_blossom/search/search_flooder.cc rand/rand_gen.cc"

{
  sed "s|^|$STIM/|" "$STIM/file_lists/source_files_no_main"
  for f in $PM_SRC; do echo "$PM/pymatching/$f"; done
} > "$OBJ/sources.txt"

# compile in parallel, skipping objects that are up to date
cat > "$OBJ/cc1.sh" <<CC1
#!/bin/sh
o="$OBJ/\$(echo "\$1" | sed 's|[/.]|_|g' | tail -c 120).o"
[ "\$o" -nt "\$1" ] || em++ $FLAGS -I"$STIM/src" -I"$PM" -c "\$1" -o "\$o"
CC1
chmod +x "$OBJ/cc1.sh"
xargs -P 8 -n 1 "$OBJ/cc1.sh" < "$OBJ/sources.txt"

em++ $FLAGS -I"$STIM/src" -I"$PM" -I"$ROOT/src/gkp_engine" "$HERE/lidmas_wasm.cpp" "$OBJ"/*.o \
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web,worker,node -sALLOW_MEMORY_GROWTH=1 \
  -sEXPORTED_FUNCTIONS=_lg_modes,_lg_checks,_lg_shot,_lg_stats,_lg_run,_lg_in,_lg_decode,_lg_phenom_shot,_lg_in4,_lg_compare \
  -sEXPORTED_RUNTIME_METHODS=HEAPF64 \
  -o "$HERE/lidmas_engine.js"
ls -l "$HERE/"
