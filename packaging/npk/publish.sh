#!/usr/bin/env bash
# Signs and announces the packed release on Nostr, pointing at the GitHub release asset.
# Usage: packaging/npk/publish.sh PACKAGE_DIR TAG   (needs NOSTR_SECRET_KEY)
set -euo pipefail
dir="${1:?usage: $0 PACKAGE_DIR TAG}"
tag="${2:?usage: $0 PACKAGE_DIR TAG}"
test -n "${NOSTR_SECRET_KEY:-}" || { echo "::error::set the repository secret NOSTR_SECRET_KEY"; exit 1; }
relays="${NOSTR_RELAYS:-wss://relay.ditto.pub
wss://nostr-01.yakihonne.com
wss://relay.primal.net}"
args=()
while IFS= read -r r; do [[ -n "${r//[[:space:]]/}" ]] && args+=(--relay "$r"); done <<< "$relays"
manifest="$(ls "$dir"/*.manifest.json)"
npk="$(basename "$manifest" .manifest.json).npk"
icon=(--icon-url "https://raw.githubusercontent.com/${GITHUB_REPOSITORY}/${tag}/docs/assets/logo-mark.svg")
npack publish "$manifest" "${args[@]}" --secret-key "$NOSTR_SECRET_KEY" "${icon[@]}" \
  --artifact-url "https://github.com/${GITHUB_REPOSITORY}/releases/download/${tag}/${npk}"
