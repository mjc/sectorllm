# Expanded from upstream's minimal 3-target Makefile (all/run/clean) to add:
#   - automatic download + quantize dependency rules
#   - configurable QEMU acceleration (kvm:tcg) and explicit raw drive format
#   - single-sector 512-byte size/signature gate, NASM listing, and hex dump
#   - automated QEMU smoke, screenshot, and exact VGA final-text verification
.PHONY: all run screenshot test clean download quantize size listing dump-boot smoke final-text check-qemu FORCE
# Changed vs upstream `qemu-system-i386 -hda boot.img`: allow KVM/TCG fallback
# and specify format=raw to silence QEMU raw-image format probing warnings.
QEMU_ACCEL ?= kvm:tcg
QEMU := qemu-system-i386 $(if $(QEMU_ACCEL),-machine accel=$(QEMU_ACCEL)) -drive file=boot.img,format=raw
QEMU_TIMEOUT ?= 5
QEMU_DONE_POLL_INTERVAL ?= 1
QEMU_DONE_STABLE_SECONDS ?= 20
QEMU_DONE_TIMEOUT ?= 300
# Added vs upstream: derive CUR_POS physical address (0x90000 + CUR_POS) directly
# from sectorllm.asm so QEMU monitor polling tracks generation progress accurately.
QEMU_CUR_POS_PHYS ?= $(shell cur="$$(sed -n 's/^[[:space:]]*%define[[:space:]]\+CUR_POS[[:space:]]\+\(0x[0-9A-Fa-f]\+\).*/\1/p' sectorllm.asm)"; [ -n "$$cur" ] && printf '0x%x' "$$(( $(or $(QEMU_SCRATCH_PHYS),0x90000) + $$cur ))")
empty :=
space := $(empty) $(empty)
# Added vs upstream: exact 300-token VGA story text asserted by `make final-text`.
QEMU_EXPECT_GENERATED_TEXT ?= $(space)Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big, red ball. She wanted to play with it, but it was too high. She asked her mom, "What are you doing?" Her mom said, "I want to play with your ball, but I will be careful."<0x0A>Lily was sad and didn't know what to do. She said, "I'm sorry, I didn't know what to do." Her mom said, "I'm sorry, Lily. I didn't know what to do."<0x0A>Lily was sad and didn't know what to do. She said, "I'm sorry, mom. I didn't know what to do. It's not anything to do."<0x0A>Lily was sad and didn't know what to do. She said, "I'm sorry, mom. I didn't know
export QEMU_EXPECT_GENERATED_TEXT
SCREENSHOT_PPM := $(if $(QEMU_SCREENSHOT),$(QEMU_SCREENSHOT),$(if $(filter 1,$(SHORT)),artifacts/qemu-screen-short.ppm,artifacts/qemu-screen.ppm))
SCREENSHOT_DELAY := $(if $(QEMU_SCREENSHOT_DELAY),$(QEMU_SCREENSHOT_DELAY),$(if $(filter 1,$(SHORT)),5,300))
NASM_SIZE_LOG ?= artifacts/nasm-size.log
LISTING ?= artifacts/sectorllm.lst
all: boot.img
# Keep FORCE below `all` so plain `make` still builds the image by default.
FORCE:
# Added vs upstream: grouped download + quantize build rules so `make` works from a fresh clone.
download: models/stories260K.bin models/tok512.bin
models/stories260K.bin models/tok512.bin &: download.sh; ./download.sh && touch models/stories260K.bin models/tok512.bin
quantize: models/stories260K_int.bin
models/stories260K_int.bin: quantize.py models/stories260K.bin models/tok512.bin; python3 quantize.py
# Changed vs upstream: split boot.bin out as a kept target (upstream deleted boot.bin inside boot.img).
boot.bin: sectorllm.asm; nasm -f bin sectorllm.asm -o boot.bin
boot.img: boot.bin models/stories260K_int.bin quantize.py; cat boot.bin models/stories260K_int.bin | dd of=$@ bs=1024 conv=notrunc count=1440
# Added vs upstream: enforce single-sector 512 B image, 0x55AA signature, and <=510 B code.
size:; @mkdir -p artifacts; tmp="$$(mktemp)"; log="$(NASM_SIZE_LOG)"; nasm -f bin sectorllm.asm -o "$$tmp" 2>"$$log"; cat "$$log"; image_size="$$(wc -c <"$$tmp")"; signature="$$(od -An -tx1 -j 510 -N 2 "$$tmp" | tr -d '[:space:]')"; boot_size="$$(sed -n 's/.*boot sector is \([0-9][0-9]*\) bytes.*/\1/p' "$$log")"; code_size="$$(sed -n 's/.*The total code is \([0-9][0-9]*\) bytes.*/\1/p' "$$log")"; rm -f "$$tmp"; [ "$$image_size" = 512 ] || { echo "FAIL: assembled binary is $$image_size bytes, expected 512" >&2; exit 1; }; [ "$$signature" = 55aa ] || { echo "FAIL: boot signature is not 55 aa at offset 510" >&2; exit 1; }; [ -n "$$boot_size" ] && [ "$$boot_size" -le 510 ] || { echo "FAIL: boot sector code is $${boot_size:-unknown} bytes, max is 510" >&2; exit 1; }; [ -n "$$code_size" ] && [ "$$code_size" -le 510 ] || { echo "FAIL: total code is $${code_size:-unknown} bytes, max is 510" >&2; exit 1; }; echo "OK: boot=$$boot_size bytes total=$$code_size bytes image=$$image_size bytes"
# Added vs upstream: disassembly listing and 512-byte boot-sector hex dump helpers.
# Use a private NASM output so parallel `listing` and `all` never race on boot.bin.
listing:; @mkdir -p "$$(dirname "$(LISTING)")" && tmp="$$(mktemp)" && trap 'rm -f "$$tmp"' EXIT && nasm -f bin -l "$(LISTING)" sectorllm.asm -o "$$tmp" && echo "OK: wrote $(LISTING)"
dump-boot: boot.bin; xxd -g1 -l 512 boot.bin
smoke:; $(MAKE) RUN_QEMU_SMOKE=1 test
check-qemu:; @for c in qemu-system-i386 timeout; do command -v "$$c" >/dev/null || { echo "missing required command: $$c" >&2; exit 127; }; done
# Added vs upstream: boot boot.img headless in QEMU, wait until CUR_POS stabilizes, dump
# VGA text RAM (0xb8000), and verify exact equality with QEMU_EXPECT_GENERATED_TEXT.
# Keep each 80-cell row until its trailing padding is trimmed, preserving a real space
# at column 80 when the following row starts with the next word.
final-text: artifacts/qemu-vga-final.txt
	@story="$$(sed -n '/Booting from Hard Disk/,$$p' "$<" | sed '1s/.*Booting from Hard Disk...//' | tr -d '\n' | sed 's/[[:space:]]*$$//')"; printf '%s\n' "$$story"; if [ "$$story" != "$$QEMU_EXPECT_GENERATED_TEXT" ]; then echo "FAIL: generated text did not exactly match expected text" >&2; exit 1; fi; echo "OK: final generated text exactly matches expected text"
artifacts/qemu-vga-final.txt: boot.img Makefile FORCE | check-qemu
	@[ -n "$(QEMU_CUR_POS_PHYS)" ] || { echo "could not derive CUR_POS address from sectorllm.asm" >&2; exit 1; }
	@mkdir -p artifacts
	@set -e; bin="artifacts/qemu-vga-final.bin"; log="artifacts/qemu-final-text.log"; addr="$(QEMU_CUR_POS_PHYS)"; rm -f "$$bin" "$@"; : >"$$log"; start=$$(date +%s); last_change=$$start; last_pos=; saw_progress=0; { while :; do now=$$(date +%s); if [ $$(( now - start )) -gt "$(QEMU_DONE_TIMEOUT)" ]; then echo "FAIL: timed out after $(QEMU_DONE_TIMEOUT)s waiting for CUR_POS to stop; monitor log follows:" >&2; cat "$$log" >&2; exit 1; fi; printf 'xp /1uh %s\n' "$$addr"; sleep "$(QEMU_DONE_POLL_INTERVAL)"; pos="$$(sed -n "s/.*$${addr#0x}:[[:space:]]*\\([0-9][0-9]*\\).*/\\1/p" "$$log" | tail -n 1)"; [ -n "$$pos" ] || continue; if [ "$$pos" != "$$last_pos" ]; then [ -z "$$last_pos" ] && [ "$$pos" = 0 ] || saw_progress=1; last_pos=$$pos; last_change=$$now; echo "CUR_POS=$$pos at $$(( now - start ))s" >&2; elif [ "$$saw_progress" = 1 ] && [ $$(( now - last_change )) -ge "$(QEMU_DONE_STABLE_SECONDS)" ]; then echo "OK: CUR_POS stable at $$pos for $(QEMU_DONE_STABLE_SECONDS)s" >&2; break; fi; done; printf 'pmemsave 0xb8000 4000 %s\nquit\n' "$$bin"; } | timeout "$$(( $(QEMU_DONE_TIMEOUT) + 30 ))" $(QEMU) -display none -monitor stdio -serial none >"$$log" 2>&1 || { echo "FAIL: qemu final text capture failed; monitor log follows:" >&2; cat "$$log" >&2; exit 1; }; [ -s "$$bin" ] || { echo "FAIL: QEMU did not write $$bin; monitor log follows:" >&2; cat "$$log" >&2; exit 1; }
	@[ "$$(wc -c <artifacts/qemu-vga-final.bin)" = 4000 ] || { echo "FAIL: VGA dump is not 4000 bytes" >&2; exit 1; }
	@xxd -p -c2 artifacts/qemu-vga-final.bin | sed 's/..$$//' | xxd -r -p | LC_ALL=C tr -c ' -~' ' ' | fold -w 80 | awk 'function emit(line,nextline,raw,trimmed) { raw=line; trimmed=raw; sub(/[[:space:]]*$$/, "", trimmed); printf "%s", trimmed; if (length(raw)==80 && substr(raw,80,1)==" " && nextline !~ /^ /) printf " "; printf "\n" } index($$0,"Booting from Hard Disk...") { started=1 } started { if (seen) emit(prev,$$0); prev=$$0; seen=1 } END { if (seen) emit(prev,"") }' >"$@"
	@echo "OK: captured final VGA text after generation stopped"
run: boot.img; $(QEMU)
# Added vs upstream: headless QEMU screendump (PPM + optional PNG via ImageMagick).
# FORCE makes each explicit screenshot request use the current QEMU launch settings.
screenshot: $(SCREENSHOT_PPM)
$(SCREENSHOT_PPM): boot.img FORCE | check-qemu
	@mkdir -p "$(@D)" artifacts
	@png="$(patsubst %.ppm,%.png,$@)"; log="artifacts/qemu-screen.log"; rm -f "$@" "$$png"; ( sleep "$(SCREENSHOT_DELAY)"; printf 'screendump %s\nquit\n' "$@" ) | timeout "$$(( $(SCREENSHOT_DELAY) + 10 ))" $(QEMU) -display none -monitor stdio -serial none >"$$log" 2>&1; [ -s "$@" ] || { echo "FAIL: QEMU did not write $@; monitor log follows:" >&2; cat "$$log" >&2; exit 1; }; echo "OK: wrote $@"; if command -v magick >/dev/null 2>&1; then magick "$@" "$$png" && echo "OK: wrote $$png"; else echo "SKIP: ImageMagick not installed; leaving PPM only"; fi
# Added vs upstream: composite build + size check + optional QEMU smoke / final-text gate.
# Smoke must observe CUR_POS advance so a live but unbooted QEMU cannot pass on timeout.
test: size boot.img
	@echo "OK: built boot.img"
	@if [ "$(RUN_FINAL_TEXT)" = 1 ]; then $(MAKE) final-text; fi
	@if [ "$(RUN_QEMU_SMOKE)" = 1 ]; then $(MAKE) check-qemu || exit $$?; mkdir -p artifacts; { sleep "$(QEMU_TIMEOUT)"; printf 'xp /1uh 0x91004\nquit\n'; } | timeout "$$(( $(QEMU_TIMEOUT) + 3 ))" $(QEMU) -display none -monitor stdio -serial none -no-reboot >artifacts/qemu-smoke.log 2>&1; pos="$$(sed -n 's/.*91004:[[:space:]]*\([0-9][0-9]*\).*/\1/p' artifacts/qemu-smoke.log | tail -n 1)"; [ -n "$$pos" ] && [ "$$pos" -gt 0 ] || { echo "FAIL: QEMU smoke did not observe guest progress; log: artifacts/qemu-smoke.log" >&2; cat artifacts/qemu-smoke.log >&2; exit 1; }; echo "OK: QEMU guest advanced CUR_POS to $$pos"; fi
# Expanded vs upstream: also remove boot.bin, artifacts/, and downloaded/quantized model files.
clean:
	rm -rf boot.img boot.bin artifacts models/stories260K.bin models/stories260K_int.bin models/tok512.bin
