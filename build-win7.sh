#!/bin/sh
# Builds the Windows 7 executables on Linux.
# Needs: rustup nightly with rust-src (build-std), and the MinGW pieces
# unpacked under ../mingw (see TESTING.md):
#   mingw/root    x86_64 MinGW dev + gcc runtime + gcc       (tools/usr/bin: x64 as, dlltool, gcc wrapper)
#   mingw/root32  i686   MinGW dev + gcc runtime + gcc       (tools32/usr/bin: x86 as, gcc wrapper)
set -e
cd "$(dirname "$0")"
MINGW="$(cd .. && pwd)/mingw"

build() {
  target="$1"; root="$2"; tools="$3"; triple="$4"; ccenv="$5"
  export PATH="$MINGW/$tools/usr/bin:$HOME/.cargo/bin:$PATH"
  export RUSTFLAGS="-C linker=rust-lld \
    -L native=$MINGW/$root/usr/$triple/lib \
    -L native=$MINGW/$root/usr/lib/gcc/$triple/16-win32 \
    -C link-arg=$MINGW/$root/usr/$triple/lib/crt2.o"
  export "$ccenv=$MINGW/$tools/usr/bin/$triple-gcc"
  cargo +nightly build --release -Z build-std=std,panic_abort --target "$target"
}

# 64-bit Windows 7+
build x86_64-win7-windows-gnu root tools x86_64-w64-mingw32 CC_X86_64_WIN7_WINDOWS_GNU
# 32-bit Windows 7 (old PCs)
build i686-win7-windows-gnu root32 tools32 i686-w64-mingw32 CC_I686_WIN7_WINDOWS_GNU

mkdir -p release
cp target/x86_64-win7-windows-gnu/release/mausely.exe release/mausely-x86_64-win7.exe
cp target/i686-win7-windows-gnu/release/mausely.exe release/mausely-i686-win7.exe
cp target/x86_64-win7-windows-gnu/release/mausely-lab.exe release/mausely-lab-x86_64-win7.exe
cp target/i686-win7-windows-gnu/release/mausely-lab.exe release/mausely-lab-i686-win7.exe
cp target/x86_64-win7-windows-gnu/release/mausely-train.exe release/mausely-train-x86_64-win7.exe
cp target/i686-win7-windows-gnu/release/mausely-train.exe release/mausely-train-i686-win7.exe
rm -rf release/models
cp -r models release/models
echo "built: release/mausely-x86_64-win7.exe release/mausely-i686-win7.exe release/models"
