#!/bin/bash
set -euo pipefail

package_dir="$(cd -- "$(dirname -- "$0")/.." && pwd -P)"
bootstrap="$package_dir/installer/.bootstrap"
uv_version="0.13.9"

case "$(uname -s)/$(uname -m)" in
    Darwin/arm64) target="aarch64-apple-darwin"; sha="5aeca67f2283f75235de40d0bd9c0a5bbc5fce23b6d48b3bf9fa1b2db08382ca" ;;
    Linux/x86_64) target="x86_64-unknown-linux-gnu"; sha="a7fbaff2b9a271d85c1bdb540941090fd1ce011797b4abeb48e4dcd39c2471d5" ;;
    Linux/aarch64) target="aarch64-unknown-linux-gnu"; sha="0797542018e541a9288855df555c8077eed06f7a47d206362030480e8ecc9f3d" ;;
    *) printf 'aeAtmos supports Apple Silicon Macs, Windows x64 and Linux. This is %s %s.\n' "$(uname -s)" "$(uname -m)" >&2; exit 1 ;;
esac

uv="$bootstrap/bin/uv"
if [[ ! -x "$uv" ]]; then
    mkdir -p "$bootstrap/downloads" "$bootstrap/bin"
    archive="$bootstrap/downloads/uv-$target.tar.gz"
    printf 'Downloading the installer helper…\n'
    curl --fail --silent --show-error --location --retry 2 \
        "https://github.com/astral-sh/uv/releases/download/$uv_version/uv-$target.tar.gz" -o "$archive"
    if command -v shasum > /dev/null; then
        printf '%s  %s\n' "$sha" "$archive" | shasum -a 256 -c - > /dev/null
    else
        printf '%s  %s\n' "$sha" "$archive" | sha256sum -c - > /dev/null
    fi
    tar -xzf "$archive" --strip-components 1 -C "$bootstrap/bin" "uv-$target/uv"
fi

export UV_PYTHON_INSTALL_DIR="$bootstrap/python"
export UV_PYTHON_CACHE_DIR="$bootstrap/downloads/python"
export UV_CACHE_DIR="$bootstrap/downloads/packages"
printf 'Preparing the installer…\n'
"$uv" --no-config python install 3.11 --no-bin > /dev/null
python="$("$uv" --no-config python find 3.11 --managed-python --no-project)"
exec "$python" -I "$package_dir/installer/install_aeatmos.py" --uv "$uv" --python-cache "$bootstrap/downloads/python" "$@"
