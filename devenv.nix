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
