# Sourced by every shell script here. Loads .env next to this file (git-ignored; copy .env.example to start).
# A variable already set in the caller's environment wins over .env, so `EXP=/x launch.sh hal` still works.
HALX_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f $HALX_DIR/.env ]]; then
  while IFS='=' read -r k v; do
    [[ $k =~ ^[A-Z_][A-Z0-9_]*$ ]] || continue
    v=${v%%#*}; v=${v%"${v##*[![:space:]]}"}   # drop a trailing comment and trailing spaces
    [[ -n "${!k:-}" ]] || export "$k=$v"
  done < "$HALX_DIR/.env"
fi
# need VAR...: stop with a clear message when a required setting is missing.
need() { for v in "$@"; do [[ -n "${!v:-}" ]] || { echo "$v is not set: add it to $HALX_DIR/.env (see .env.example)" >&2; exit 1; }; done; }
