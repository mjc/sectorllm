# Added vs upstream: reproducible Nix devenv shell providing the build,
# quantization, and headless QEMU verification toolchain.
{ pkgs, ... }:
{
  packages = [
    pkgs.coreutils
    pkgs.curl
    pkgs.gnumake
    pkgs.imagemagick
    pkgs.nasm
    pkgs.qemu
    pkgs.xxd
    (pkgs.python3.withPackages (ps: [ ps.numpy ]))
  ];
}
