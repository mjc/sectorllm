;;                _             _ _
;; ___  ___  ___| |_ ___  _ __| | |_ __ ___
;; / __|/ _ \/ __| __/ _ \| '__| | | '_ ` _ \
;; \__ \  __/ (__| || (_) | |  | | | | | | | |
;; |___/\___|\___|\__\___/|_|  |_|_|_| |_| |_|
;;
;; The world's smallest llama2 inference engine.
;; This software is dedicated to the public domain.
;; It can be used, modified, and distributed without any restrictions.
;; Written by: rdmsr
;;
;; Summary of architectural changes vs upstream (1,189 B across 3 sectors):
;;   - Fits the entire engine into a single 512-byte boot sector (502 B code +
;;     8 zero bytes including GDT base[31:24] + 0xAA55), eliminating Stage 2.
;;   - Switches arithmetic from Q16.16 fixed-point + exp/silu LUTs to hardware
;;     x87 float32/80-bit FPU (fsqrt RMSNorm, f2xm1/fscale exp for softmax & SiLU).
;;   - Replaces 15 real-mode segment constants with FS=0x1000 (freq_cis + combined
;;     17-paragraph emb/string table) and a flat 4 GB GS cursor (W_LAYERS) walking
;;     layer-interleaved weights in exact execution order.
;;   - Replaces two-pass R_ATT attention with single-pass online attention, fusing
;;     residual adds and RMSNorm+matmul transitions into shared primitives.

bits 16
org 0x7c00

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; Model parameters & memory map (DS = ES = 0x9000, FS = 0x1000, GS = 4GB)    ;;
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
; Dropped unused upstream macros (DIM_LOG, SEQ, Q16_SHIFT_INLINE) because x87
; divides directly by c_dim=64 and RoPE indexes freq_cis without a SEQ macro.
%define DIM         64
%define HIDDEN      172
%define LAYERS      5
%define HEADS       8
%define KV_HEADS    4
%define HEAD_DIM    (DIM / HEADS)
%define KV_DIM      (KV_HEADS * HEAD_DIM)
%define VOCAB       512
%define TOKEN_COUNT 300

; Simplified model layout vs upstream's 15 paragraph-aligned W_* segment macros:
;   - Removed the 32-byte model header and 6 KB exp/silu LUTs (MODEL_BASE=0x2002,
;     P_LUT) so freq_cis starts directly at FS:0x0000 (physical 0x10000).
;   - Combined float32 embeddings (256 B) and NUL-terminated strings (16 B) into
;     17-paragraph (272 B) slots at S_TOK for O(1) lookup, removing VOCAB_PTR scan.
;   - Interleaved all layer tensors contiguously starting at flat address W_LAYERS
;     so GS:ESI streams weights monotonically without per-tensor segment math.
%define S_TOK       0x1400      ; 0x14000..0x35FFF: 512 * 17 paras (256B f32 emb + 16B NUL str)
%define W_LAYERS    0x36000     ; contiguous layers[0..4] + rms_final + lm_head

; Compacted scratch layout in DS = ES = 0x9000 vs upstream:
;   - Dropped R_XB2, R_MAX, R_BEST, CUR_LAYER, and R_ATT (argmax keeps best on x87
;     stack + DX, KV_PTR high byte doubles as layer counter, attention is 1-pass).
;   - Placed R_Q at 0x0200 (1 page above R_XB=0x0100 so `inc bh` switches R_XB->R_Q
;     and R_XB->R_HB in 2 bytes) with K at 0x0300 and V immediately after at 0x0380.
;   - Replaced separate K_CACHE_SEG (1 MB) / V_CACHE_SEG (2 MB) banks with one
;     interleaved [K(128B), V(128B)] slot per timestep at KV_PTR (80..16 MB).
%define R_X         0x0000      ; float32[64]
%define R_XB        0x0100      ; float32[64]
%define R_Q         0x0200      ; Q=0x0200, K=0x0300, V=0x0380 (overlaps R_HB)
%define R_K         0x0300      ; K(128B) followed immediately by V(128B)
%define R_HB        0x0200      ; float32[2*172]
%define KV_PTR      0x1000      ; dword KV layer base (0x05000000..0x01000000)
%define CUR_POS     0x1004      ; word (physical 0x91004)


;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; Boot sector (entire 502-byte engine; upstream Stage 2 at 0x7E00 removed)   ;;
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
entry:
    ; Changed vs upstream: keeps `cli`/`sti` around unreal-mode setup because no
    ; protected-mode IDT is installed; also drops `xor ax, ax`, segment zeroing,
    ; explicit `mov sp, 0x7c00`, and the Stage-2 INT 13h read. Relies on SeaBIOS
    ; (DS=ES=0, CR0=0x10, AX=0xAA55, A20 enabled). Swapping SP with AX=0xAA55
    ; points the stack at zeroed RAM so upper DAP LBA words are already zero.
    xchg sp, ax

    ; Changed vs upstream: shrunk unreal-mode entry by loading only GS (not DS/ES)
    ; with a 4 GB flat descriptor at GDT index 2 (DPL=3). Reuses CR0=0x00000010:
    ; `inc ax` sets PE=1 AND produces selector 0x0011 (index 2, RPL=1), then
    ; `dec ax` clears PE=0 AND leaves AX=0x0010 (exact DAP size byte) for below.
    cli                         ; mask IRQs while CR0.PE is briefly set without a protected IDT
    lgdt [gdt_desc]
    mov eax, cr0                ; 0x00000010 in QEMU/SeaBIOS
    inc ax                      ; PE = 1, selector 0x0011 (index 2, RPL=1)
    mov cr0, eax
    mov gs, ax
    dec ax                      ; PE = 0, AX = 0x0010
    mov cr0, eax
    sti                         ; BIOS disk services require interrupts after returning to real mode

    ; Changed vs upstream: eliminated the static 16-byte `dap` table by pushing
    ; the DAP onto the zeroed stack, and start at LBA 1 (immediately after this
    ; single 512 B boot sector) instead of LBA 3. Relies on SeaBIOS BL=0 (`mov bh, 0x10`
    ; sets BX=0x1000 in 2 B) and reuses AX=0x0010 both as DAP size and (via 1-byte
    ; `xchg cx, ax`) as the 16-chunk loop count (16 * 64 = 1024 sectors: 0x10000..0x8FFFF).
    mov bh, 0x10                ; BX = 0x1000 (BL == 0 at SeaBIOS entry)
    mov fs, bx                  ; FS = 0x1000 (freq_cis at FS:0x0000)
    push 1                      ; LBA = 1
    push bx                     ; target segment = 0x1000
    push es                     ; target offset = 0x0000
    push DIM                    ; 64 sectors per read
    push ax                     ; DAP size = 0x0010
    mov si, sp
    xchg cx, ax                 ; CX = 16 chunks (16 * 64 = 1024 sectors: 0x10000..0x8FFFF)
.load:
    mov ah, 0x42
    int 0x13
    ; Changed vs upstream: single 32-bit add advances DAP segment (+0x0800 = 32 KB)
    ; and LBA (+0x0040 = 64 sectors) simultaneously; its upper imm16 word (0x0040)
    ; is reused as `c_dim = 64` for RMSNorm's `fidiv`, saving a separate constant.
    add dword [si + 6], 0x00400800
c_dim equ $ - 2                 ; literal word 0x0040 = 64 = DIM!
    loop .load

    ; Changed vs upstream: `les dx, [si + 4]` reads [offset=0x0000, seg=0x9000]
    ; from the finished DAP in one 3-byte instruction, setting ES=0x9000 and DX=0.
    ; Because quantize.py swaps control tokens 0 and 1, DX=0 is BOS (no `mov dx, 1`).
    ; Loop limit is kept on the stack instead of checking CUR_POS every token.
    les dx, [si + 4]
    push TOKEN_COUNT + 1        ; 1 BOS + 300 generated tokens

.gen_loop:
    ; Changed vs upstream: replaced separate Q16.16 embedding copy and linear
    ; VOCAB_PTR string scan (`print_token`) with one O(1) indexed copy from
    ; S_TOK + token*17 paras. `rep movsw` copies the 256-byte float32 embedding
    ; into R_X, leaving DI=R_XB (0x0100) and SI=256 pointing straight at the
    ; NUL-terminated token string (control tokens 0..2 are empty strings).
    imul ax, dx, 17
    add ax, S_TOK
    mov ds, ax
    xor si, si
    xor di, di
    mov cl, DIM * 2
    rep movsw                   ; SI = 256 (&str), DI = R_XB (0x0100), CX = 0
    ; Inlined upstream `print_token`: loops until NUL instead of scanning from
    ; token 0; reuses BX=0 from argmax tail (BOS on iter 0 is "" so skips int 10h).
    mov ah, 0x0E                ; BX == 0 from `inc bx` after .arg (iter 0 BOS is "")
.pt:
    lodsb
    test al, al
    jz .pt_done
    int 0x10
    jmp short .pt
.pt_done:
    push es
    pop ds                      ; DS = ES = 0x9000
    ; Changed vs upstream: decrement stack token counter and halt in place (`jz $`)
    ; instead of comparing CUR_POS against TOKEN_COUNT + jumping to `cli; hlt`.
    pop ax
    dec ax
    jz $
    push ax

    ; Changed vs upstream: inlined `forward` and replaced per-layer segment offsets
    ; with a single monotonic GS:ESI cursor (`W_LAYERS`) and a 1-byte layer counter
    ; in the high byte of a fully initialized KV_PTR that selects each layer's 16 MB bank.
    ; Layer 0's initial RMSNorm + WQKV runs before `.layer` so the bottom of `.layer`
    ; can unconditionally fuse W2 + next layer's RMSNorm + WQKV (or final RMSNorm +
    ; LM head on layer 4) in one call!
    mov esi, W_LAYERS
    mov dword [KV_PTR], 0x05000000 ; initialize full cache pointer before layer 0
    call do_rmsnorm_matmul      ; Layer 0: R_XB = rmsnorm(R_X), [Q, K, V] -> 0x0200..0x03FF; DI = 0x0400

.layer:
    push esi                    ; save wo pointer (ESI already advanced past wqkv)

    ; Changed vs upstream `apply_rope`: replaced separate Q and K Q16.16 loops
    ; with one forwards x87 loop over all 48 (x0, x1) pairs from Q start (0x0200)
    ; through K end (0x0380), using (sin, cos) pairs at FS:0x0000 and `call fstp_di`
    ; to store [new_x0, new_x1] while advancing DI by +8.
    ; `shr di, 1` turns DI=0x0400 (end of [Q,K,V]) into 0x0200 (R_Q) in 2 bytes.
    ; `imul ebx, [CUR_POS], 32` reads the 32-bit zero-extended CUR_POS (upper word
    ; in scratch RAM is 0) so EBX high word is cleared for KV cache indexing below.
    shr di, 1                   ; DI: 0x0400 -> 0x0200 = R_Q!
    mov cl, (HEADS + KV_HEADS) * 4
    imul ebx, [CUR_POS], 32     ; dword [CUR_POS] has high word 0 -> EBX = CUR_POS * 32!
.rope_p:
    mov si, di
    and si, 31                  ; (pair % 4) * 8 since R_Q=0x0200 is 32B-aligned
    fld dword [di]              ; x0
    fld dword [fs:bx + si + 4]  ; cos, x0
    fld dword [fs:bx + si]      ; sin, cos, x0
    fmul st2, st0               ; sin, cos, x0*sin
    fmul dword [di + 4]         ; x1*sin, cos, x0*sin
    fld dword [di]              ; x0, x1*sin, cos, x0*sin
    fmul st0, st2               ; x0*cos, x1*sin, cos, x0*sin
    fsubrp                      ; new_x0, cos, x0*sin
    call fstp_di                ; [di] = new_x0, DI += 4 (now [di] is x1!)
    fmul dword [di]             ; x1*cos, x0*sin
    faddp                       ; new_x1
    call fstp_di                ; [di] = new_x1, DI += 4
    loop .rope_p

    ; Changed vs upstream `cache_kv` + `get_kv_ptr`: K and V are contiguous in
    ; scratch (R_K=0x0300, R_V=0x0380) and stored together in one 256-byte slot at
    ; KV_PTR + CUR_POS*256, reusing EBX=CUR_POS*32 (`shl ebx, 3`) with a single
    ; 256-byte byte-copy loop (`mov ch, 1` since CL==0 after `loop .rope_p`).
    shl ebx, 3                  ; CUR_POS * 256 (EBX high word already 0 from RoPE!)
    add ebx, [KV_PTR]
    mov si, R_K                 ; R_K followed immediately by R_V
    mov ch, 1                   ; CX = 256 bytes (CL == 0 after loop .rope_p)
.cache:
    lodsb
    mov [gs:ebx], al
    inc bx                      ; aligned to 256B slot so BX never wraps mid-slot
    loop .cache

    ; Changed vs upstream `attention` + `get_att_ptr`: replaced two-pass Q16.16
    ; softmax (write scores to R_ATT, find max, exp_lut lookup, then weighted sum
    ; of V) with single-pass online x87 attention. For each head h (7..0) and
    ; timestep t (0..CUR_POS): compute exact w = exp(dot(Q, K) / sqrt(8)) via x87
    ; f_exp, accumulate sum += w and R_XB[h] += w * V[t] immediately, then divide
    ; R_XB[h] by sum once after the t loop. Eliminates R_ATT and max-subtraction.
    mov bp, HEADS - 1           ; h = 7..0
.att_h:
    fldz                        ; st0 = sum = 0
    xor dx, dx                  ; t = 0..CUR_POS
    mov esi, [KV_PTR]
    imul ax, bp, 16
    and al, 0xE0                ; (bp >> 1) * 32
    xchg ax, si                 ; ESI = &K[l][0][kvh] (low 16 of KV_PTR is 0!)
    call att_bx_cx              ; BX = DI = &R_XB[h], CL = HEAD_DIM
.att_t:
    inc bh                      ; BX = &Q[h] (R_Q = 0x0200, R_XB = 0x0100!)
    fldz                        ; dot, sum
.qk_d:
    call fld_gs_fmul_bx_add
    loop .qk_d
    fmul dword [cs:c_inv_sqrt8]
    call f_exp                  ; w = exp(score), sum
    fadd st1, st0               ; sum += w
    ; After reading 32B of K[t][kvh], +96 bytes lands on V[t][kvh] (+128B from K);
    ; after reading 32B of V[t][kvh], +96 bytes lands on K[t+1][kvh] (+256B slot).
    call next_kv_bx_cx          ; ESI += 96 -> &V[l][t][kvh]; BX = DI = &R_XB[h], CL = 8
.v_mac:
    call fld_gs_esi
    test dx, dx                 ; overwrite R_XB[h] on t=0, accumulate on t>0
    call fmul_fstp_add_di
    loop .v_mac
    fstp st0                    ; pop w
    call next_kv_bx_cx          ; ESI += 96 -> &K[l][t+1][kvh]; BX = DI = &R_XB[h], CL = 8
    inc dx
    cmp dx, [CUR_POS]
    jbe .att_t

    ; Normalize R_XB[h][0..7] by sum (BX = DI = &R_XB[h], CL = 8 already!)
.v_div:
    fld dword [di]
    call fdiv_fstp_di
    loop .v_div
    fstp st0                    ; pop sum

    dec bp
    jns .att_h

    ; Changed vs upstream: fused WO matmul + residual add (`vadd_rx`) + FFN
    ; RMSNorm + W13 matmul into one `matmul_rx_and_norm` call. Because `.att_h`
    ; counts h down to 0, BX is already 0x0100 (R_XB) on exit!
    pop esi                     ; wo[l]
    call matmul_rx_and_norm     ; R_X += wo * R_XB; R_HB = w13 * rmsnorm(R_X); BX = R_XB, ESI = w2[l]

    ; Changed vs upstream `silu_gate`: replaced Q16.16 `silu_lut` lookup with
    ; exact inline x87 SiLU: gate / (1 + exp(-gate)) * up, reusing `f_exp` and
    ; `fstp_di`. `inc bh` advances BX from R_XB (0x0100) to R_HB (0x0200), which
    ; stays set as the input pointer for W2 below.
    inc bh
    mov di, bx
    mov cl, HIDDEN
.silu:
    fld dword [di]
    fld st0
    fchs
    call f_exp
    fld1
    faddp
    fdivp
    fmul dword [di + HIDDEN * 4]
    call fstp_di
    loop .silu

    ; Changed vs upstream: fused W2 + residual add + next layer's RMSNorm + WQKV
    ; (or on layer 4, rms_final + lm_head logits into 0x0200..0x09FF) into one
    ; call, eliminating separate post-loop final RMSNorm and LM-head calls.
    call matmul_rx_and_norm     ; l<4: [Q,K,V] DI=0x0400; l=4: logits DI=0x0A00, BX=0x0100

    dec byte [KV_PTR + 3]       ; 5 -> 4 -> 3 -> 2 -> 1 -> 0
    jnz .layer

    ; Changed vs upstream: replaced forward Q16.16 argmax (`R_MAX`/`R_BEST` vars)
    ; with a backwards x87 scan (511..0) using `fcomi`/`cmovae`/`fcmovb` starting
    ; directly from DI=0x0A00 and BX=0x0100 (`dec bl` -> 0x01FF = 511).
    ; After `dec bx` underflows to 0xFFFF, `inc bx` resets BX=0 for next `.pt`!
    dec bl                      ; BX: 0x0100 -> 0x01FF = VOCAB - 1!
    fld dword [di - 4]          ; best = logits[511]
.arg:
    sub di, 4
    fld dword [di]
    fcomi st0, st1
    cmovae dx, bx
    fcmovb st0, st1
    fstp st1
    dec bx
    jns .arg
    inc bx                      ; BX: 0xFFFF -> 0x0000 (page 0 for next .pt!)
    fstp st0

    ; Halt on EOS/BOS/<unk> (tokens 0..2); otherwise advance position and repeat.
    cmp dx, 2
    jbe $
    inc word [CUR_POS]
    jmp .gen_loop


;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; Shared x87 helpers (all packed inside Sector 1; replaces upstream helpers) ;;
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

; Changed vs upstream: replaces separate `do_matmul` + `vadd_rx` + `do_rmsnorm`
; + `do_matmul` calls with one fallthrough chain:
;   matmul_rx_and_norm -> do_rmsnorm_matmul -> matmul
; Residual accumulation is controlled entirely in assembly via CF (`stc` for
; residual projections into R_X, `clc` for non-residual projections).
matmul_rx_and_norm:
    xor di, di
    stc                         ; CF = 1 -> accumulate residual into R_X
    call matmul                 ; residual matmul into R_X; leaves DI = R_XB, ESI = next rms
do_rmsnorm_matmul:
    ; Changed vs upstream `rmsnorm` + `inv_sqrt`: replaced Q16.16 Newton-Raphson
    ; inverse square root with hardware x87 `fidiv` + `fsqrt` (using `c_dim=64`
    ; aliased inside `.load`'s imm32). Normalization shares `fld_gs_fmul_bx_add`
    ; and `fdiv_fstp_di`, leaving DI=0x0200 (R_Q/R_HB/logits) and BX=0x0100 (R_XB).
    xor bx, bx                  ; R_X
    mov cl, DIM
    fldz
.sum:
    fld dword [bx]
    call fmul_bx_add
    loop .sum
    fidiv word [cs:c_dim]       ; divide by DIM (64)
    fsqrt
    xor bx, bx                  ; R_X
    mov cl, DIM
.norm:
    fldz                        ; 0.0 + w[i]*x[i] -> lets us share fld_gs_fmul_bx_add!
    call fld_gs_fmul_bx_add
    call fdiv_fstp_di
    loop .norm
    fstp st0
    clc                         ; CF = 0 -> overwrite output buffer
matmul:
    ; Changed vs upstream `do_matmul` + `matmul`: reads [f32 scale, u8 cols,
    ; u16 rows] directly from GS:ESI instead of taking segment/shape arguments in
    ; registers and loading a trailing Q16.16 scale. Converts signed int8 weights
    ; via stack `fild word [esp]`, multiplies by scale, and folds residual `vadd`
    ; inline whenever CF was set by `matmul_rx_and_norm` (captured in DH via `sbb`).
    call fld_gs_esi             ; scale (a32 gs lodsd preserves CF!)
    sbb ah, ah                  ; AH = 0xFF if residual (CF=1), 0x00 otherwise
    a32 gs lodsb                ; AL = cols (preserves AH)
    xchg dx, ax                 ; DL = cols, DH = residual mask
    a32 gs lodsw                ; rows
    xchg bp, ax
.row:
    fldz
    mov cl, dl                  ; CH is always 0
    push bx
.dot:
    a32 gs lodsb
    cbw
    push ax
    fild word [esp]
    pop ax
    call fmul_bx_add
    loop .dot
    pop bx
    test dh, dh
    call fmul_fstp_add_di
    dec bp
    jnz .row
    fstp st0
    ret

; Changed vs upstream: unified store helper shared by .v_mac, matmul, .v_div,
; .silu, .rope_p, and rmsnorm.norm. `fmul st0, st1` preserves ZF from the caller's
; `test`, and `db 0x3D` (`cmp ax, 0xF1D8`) swallows `fdiv st0, st1` on fallthrough.
fmul_fstp_add_di:
    fmul st0, st1
    jz fstp_di
    fadd dword [di]
    db 0x3D                     ; cmp ax, 0xF1D8: swallows `fdiv st0, st1` on fallthrough!
fdiv_fstp_di:
    fdiv st0, st1
fstp_di:
    fstp dword [di]
    scasd
    ret

; Shared head-pointer setup for single-pass attention (replaces `get_att_ptr`).
next_kv_bx_cx:
    add esi, 96
att_bx_cx:
    imul bx, bp, 32
    inc bh                      ; BX = R_XB + bp * 32
    mov di, bx                  ; DI = R_XB + bp * 32
    mov cl, HEAD_DIM
    ret

; Changed vs upstream: replaces the 6 KB `exp_lut` and `silu_lut` tables with an
; exact 23-byte x87 exponential: exp(x) = 2^(x * log2(e)) via f2xm1 + fscale.
f_exp:
    fldl2e
    fmulp
    fld st0
    frndint
    fsub st1, st0
    fxch
    f2xm1
    fld1
    faddp
    fscale
    fstp st1
    ret

; Shared FMA step used by rmsnorm.sum, rmsnorm.norm, .qk_d, and matmul.dot.
fld_gs_fmul_bx_add:
    call fld_gs_esi
fmul_bx_add:
    fmul dword [bx]
    add bx, 4
    faddp
    ret

c_inv_sqrt8:
    dd 0x3eb504f3               ; 1 / sqrt(8) (replaces Q16.16 23170 scale in attention)

; Stream one float32 from flat 4 GB GS:ESI and advance ESI by 4.
fld_gs_esi:
    fld dword [gs:esi]
    a32 gs lodsd
    ret

; Changed vs upstream 24-byte `gdt_desc` + 2-entry `gdt` (null + DPL=0 data):
;   - Overlaps `gdt_desc`'s 2-byte limit with the last 2 bytes of `fld_gs_esi`
;     (0xAD, 0xC3 -> limit 0xC3AD >= 23) and its 4-byte base (`gdt - 16`) with
;     the first 4 bytes of entry 2 (limit_lo + base[15:0] = 0x0000).
;   - Uses DPL=3 (`0xF2`) so selector 0x0011 (RPL=1, index 2) passes privilege
;     checks; byte 7 (base[31:24]) is the explicit `db 0` at offset 509!
gdt_desc equ $ - 2
gdt:
    dw gdt - 16
    db 0, 0, 0
    db 0xF2, 0xCF

_code_end:
%assign bootsector_size $ - $$
%assign code_size _code_end - $$
%warning boot sector is bootsector_size bytes.
%warning The total code is code_size bytes.
; Changed vs upstream: removed Stage 2 (`times 1536-($-$$)`) and guard byte 509
; at assembly time so GDT byte 7 is guaranteed 0x00 immediately before 0xAA55.
times 509 - ($ - $$) db 0
db 0                            ; GDT byte 7 (base[31:24] = 0x00)
dw 0xAA55
