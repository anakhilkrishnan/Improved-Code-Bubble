#!/usr/bin/env bash
# Put another version of a library into External/.
#
#   Tools/update_external.sh eigen 3.4.0
#   Tools/update_external.sh boost-math 1.79.0
#   Tools/update_external.sh algoim da1d81499608e1d499695d255f0233140b8c81e8     (it has no releases: a commit)
#   Tools/update_external.sh eigen 3.4.0 --from /path/to/eigen-3.4.0.tar.gz      (no internet, or already downloaded)
#
# Downloads the release, replaces External/<library>, and writes External/VERSIONS and External/SHA256SUMS anew.
# It does not commit: look at the change, test it, then commit it by itself.

top=$(cd "$(dirname "$0")/.." && pwd) || exit 2
ext=$top/External
die() { echo "error: $*" >&2; exit 2; }

lib=${1:-}; ver=${2:-}; from=""
[ "${3:-}" = --from ] && from=${4:-}
if [ -z "$lib" ] || [ -z "$ver" ]; then sed -n '2,11s/^# \{0,1\}//p' "$0"; exit 2; fi

# where each library comes from, and which parts of it the code needs
case $lib in
    eigen)      url=https://gitlab.com/libeigen/eigen/-/archive/$ver/eigen-$ver.tar.gz
                keep="Eigen COPYING.*" ;;
    boost-math) url=https://github.com/boostorg/math/archive/refs/tags/boost-$ver.tar.gz
                keep="include LICENSE" ;;
    algoim)     url=https://github.com/algoim/algoim/archive/$ver.tar.gz
                keep="algoim LICENSE" ;;
    *) die "unknown library '$lib' (eigen, boost-math or algoim)" ;;
esac

tmp=$(mktemp -d) || die "no temporary folder"
trap 'rm -rf "$tmp"' EXIT
if [ -n "$from" ]; then
    cp "$from" "$tmp/a.tar.gz" || die "cannot read $from"
else
    echo "downloading $url"
    if command -v curl > /dev/null; then curl -fsSL -o "$tmp/a.tar.gz" "$url"; else wget -q -O "$tmp/a.tar.gz" "$url"; fi \
        || die "download failed. Fetch it on another machine and use --from <file>:  $url"
fi
sum=$(sha256sum "$tmp/a.tar.gz" | cut -d' ' -f1)

# the same version as before must be the same archive
old=$(awk -v l="$lib" '$1 == l {print $2, $3}' "$ext/VERSIONS" 2>/dev/null)
if [ "${old% *}" = "$ver" ] && [ "${old#* }" != "$sum" ]; then
    die "this is not the archive that VERSIONS records for $lib $ver
       recorded ${old#* }
       this one $sum"
fi

mkdir "$tmp/x" && tar xzf "$tmp/a.tar.gz" -C "$tmp/x" --strip-components=1 || die "cannot unpack the archive"
mkdir "$tmp/new"
( cd "$tmp/x" && for k in $keep; do [ -e "$k" ] || { echo "error: no $k in the archive" >&2; exit 1; }; cp -R "$k" "$tmp/new/"; done ) || exit 2

rm -rf "${ext:?}/$lib" && mv "$tmp/new" "$ext/$lib" || die "cannot replace $ext/$lib"
chmod -R u+rwX,go+rX,go-w "$ext/$lib"
{ [ -f "$ext/VERSIONS" ] && grep -v "^$lib " "$ext/VERSIONS" | grep -v '^#'; echo "$lib $ver $sum $url"; } | LC_ALL=C sort > "$tmp/v"
{ echo "# library version sha256-of-the-archive archive"; cat "$tmp/v"; } > "$ext/VERSIONS"
( cd "$ext" && find . -mindepth 2 -type f | sed 's#^\./##' | LC_ALL=C sort | xargs sha256sum ) > "$tmp/s" && mv "$tmp/s" "$ext/SHA256SUMS"
chmod 644 "$ext/VERSIONS" "$ext/SHA256SUMS"
echo "External/$lib is now $ver ($(find "$ext/$lib" -type f | wc -l) files). Test it, then commit External/ by itself:"
echo "    git add External && git commit -m \"External: $lib $ver\""
