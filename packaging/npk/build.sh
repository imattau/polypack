#!/usr/bin/env bash
# Builds the npack package (https://github.com/imattau/npack) for this repo.
# Usage: packaging/npk/build.sh VERSION PUBLISHER OUTPUT_DIR
set -euo pipefail
version="${1:?usage: $0 VERSION PUBLISHER OUTPUT_DIR}"
publisher="${2:?usage: $0 VERSION PUBLISHER OUTPUT_DIR}"
out="$(mkdir -p "${3:?usage: $0 VERSION PUBLISHER OUTPUT_DIR}" && cd "$3" && pwd)"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
root="$work/root"

# The built TypeScript library plus its runtime dependencies. Run `npm ci` first.
(cd "$repo" && npm pack --pack-destination "$work" >/dev/null)
mkdir -p "$root/share/polypack"
npm install --prefix "$root/share/polypack" --omit=dev --omit=peer --legacy-peer-deps \
  --no-audit --no-fund --no-package-lock "$work"/*.tgz
rm -rf -- "$root/share/polypack/package.json" "$root/share/polypack/node_modules/.bin"
mkdir -p "$root/share/icons/hicolor/scalable/apps"
cp "$repo/docs/assets/logo-mark.svg" "$root/share/icons/hicolor/scalable/apps/polypack.svg"

artifact="polypack-$version-linux-any.npk"
mkdir -p "$root/.npack"
jq -n --arg publisher "$publisher" --arg version "$version" --arg artifact "$artifact" \
  --arg date "$(date -u +%F)" \
  '{publisher:$publisher,name:"polypack",version:$version,artifact:$artifact,sha256:"",
    dependencies:[],conflicts:[],os:"linux",arch:"any",format:"npk",runtime_requires:[],provides:[],
    app:({summary:"Embedded graph and vector memory for local-first apps",description:"The Polypack JavaScript library and its runtime dependencies, installed under share/polypack/node_modules.",homepage:"https://github.com/imattau/polypack",license:"MIT",categories:["Development","Library"],support_url:"https://github.com/imattau/polypack/issues",icon:"share/icons/hicolor/scalable/apps/polypack.svg"} + {release_date:$date})}' > "$root/.npack/manifest.json"

npack pack "$root" --output "$out/$artifact"
npack manifest "$out/$artifact" --output "$out/${artifact%.npk}.manifest.json"
npack verify "$out/${artifact%.npk}.manifest.json"
echo "packed $out/$artifact"
