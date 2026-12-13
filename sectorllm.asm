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

bits 16
org 0x7c00

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; Model parameters & memory map (DS = ES = 0x9000, FS = 0x2000, GS = 4GB)    ;;
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
%define DIM         64
%define HIDDEN      172
%define LAYERS      5
%define HEADS       8
%define KV_HEADS    4
%define HEAD_DIM    (DIM / HEADS)
%define KV_DIM      (KV_HEADS * HEAD_DIM)
%define VOCAB       512
%define TOKEN_COUNT 300

; Real-mode segments & flat GS addresses
%define S_TOK       0x2400      ; 0x24000..0x45FFF: 512 * 17 paras (256B f32 emb + 16B NUL str)
%define W_LAYERS    0x46000     ; contiguous layers[0..4] + rms_final + lm_head

; Scratch offsets in DS = ES = 0x9000
%define R_X         0x0000      ; float32[64]
%define R_XB        0x0100      ; float32[64]
%define R_V         0x0200      ; V=0x0200, K=0x0280, Q=0x0300 (overlaps R_HB)
%define R_Q         0x0300      ; float32[64]
%define R_HB        0x0200      ; float32[2*172]
%define R_ATT       0x7FFC      ; float32[512] (0x7FFC positive for t=0, >=0x8000 negative for t>0!)
%define KV_PTR      0x1000      ; dword KV layer base (0x05000000..0x01000000)
%define CUR_POS     0x1004      ; word (physical 0x91004)


;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; Boot sector                                                                ;;
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
entry:
    xchg sp, ax

    ; Load stage 2 (1 sector at 0x0000:0x7E00)
    mov bh, 0x7E
    mov ax, 0x0201
    mov cl, 2
    int 0x13

    ; Enter unreal mode (GS = 4GB flat via GDT entry 2, DPL=3)
    lgdt [gdt_desc]
    mov eax, cr0                ; 0x60000010 in QEMU/SeaBIOS
    inc ax                      ; PE = 1, selector 0x0011 (index 2, RPL=1)
    mov cr0, eax
    mov gs, ax
    dec ax                      ; PE = 0, AX = 0x0010
    mov cr0, eax

    ; Build DAP on stack and load model from LBA 2
    mov bp, 0x2000
    mov fs, bp                  ; FS = 0x2000 (freq_cis at FS:0x0000)
    push cx                     ; LBA = 2 (CX is still 0x0002 from stage-2 read!)
    push bp                     ; target segment = 0x2000
    push es                     ; target offset = 0x0000
    push DIM                    ; 64 sectors per read
    push ax                     ; DAP size = 0x0010
    mov si, sp
    mov cl, 14                  ; 14 * 64 = 896 sectors (448 KB: 0x20000..0x8FFFF)
.load:
    mov ah, 0x42
    int 0x13
    add dword [si + 6], 0x00400800
c_dim equ $ - 2                 ; literal word 0x0040 = 64 = DIM!
    loop .load

    ; ES = 0x9000, DX = 0 (from final DAP segment:offset pair; DS is set at .pt_done)
    les dx, [si + 4]

    inc dx                      ; DX = BOS (1)
    push TOKEN_COUNT + 1        ; 1 BOS + 300 generated tokens

.gen_loop:
    ; Copy f32 emb[DX] -> R_X (DI: 0 -> R_XB) and print NUL-terminated string at SI=256
    imul ax, dx, 17
    add ax, S_TOK
    mov ds, ax
    xor si, si
    xor di, di
    mov cl, DIM * 2
    rep movsw                   ; SI = 256 (&str), DI = R_XB (0x0100), CX = 0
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
    pop ax
    dec ax
    jz $
    push ax

    mov esi, W_LAYERS
    mov byte [KV_PTR + 3], LAYERS ; KV_PTR = 0x05000000 -> 0x01000000 (80..16 MB)

.layer:
    call do_rmsnorm_matmul      ; R_XB = rmsnorm(R_X), [V, K, Q] -> 0x0200..0x03FF; DI = 0x0400, ESI -> wo
    push esi                    ; save wo pointer

    ; Single-loop backwards RoPE in-place on Q and K (0x03F8 down to 0x0280, 48 pairs)
    mov cl, (HEADS + KV_HEADS) * 4
    imul ebx, [CUR_POS], 32     ; dword [CUR_POS] has high word 0 -> EBX = CUR_POS * 32!
.rope_p:
    sub di, 8
    mov si, di
    and si, 31                  ; (pair % 4) * 8 since R_V=0x0200 is 32B-aligned
    fld dword [fs:bx + si]      ; sin
    fld dword [fs:bx + si + 4]  ; cos, sin
    fld dword [di]              ; x0, cos, sin
    fld dword [di + 4]          ; x1, x0, cos, sin
    fld st1                     ; x0, x1, x0, cos, sin
    fmul st0, st3               ; x0*cos, x1, x0, cos, sin
    fld st1                     ; x1, x0*cos, x1, x0, cos, sin
    fmul st0, st5               ; x1*sin, x0*cos, x1, x0, cos, sin
    fsubp                       ; new_x0, x1, x0, cos, sin
    fstp dword [di]             ; x1, x0, cos, sin
    fmulp st2, st0              ; x0, x1*cos, sin
    fmulp st2, st0              ; x1*cos, x0*sin
    faddp                       ; new_x1
    fstp dword [di + 4]
    loop .rope_p

    ; Cache V and K (256B contiguous [V(128B), K(128B)] at KV_PTR + pos*256)
    shl ebx, 3                  ; CUR_POS * 256 (EBX high word already 0 from RoPE!)
    add ebx, [KV_PTR]
    mov si, R_V                 ; R_V followed immediately by R_K
    mov ch, 1                   ; CX = 256 bytes (CL == 0 after loop .rope_p)
.cache:
    lodsb
    mov [gs:ebx], al
    inc bx                      ; aligned to 256B slot so BX never wraps mid-slot
    loop .cache

    ; Multi-head attention (R_XB overwritten on t=0 via R_ATT=0x7FFC sign check!)
    mov bp, HEADS - 1           ; h = 7..0
.att_h:
    ; 1. Fused QK dot + /sqrt(8) + exp + sum (no max pass needed in x87!)
    fldz                        ; st0 = sum = 0
    call set_att_dx             ; DI = R_ATT, DX = CUR_POS + 1
    mov esi, [KV_PTR]
    imul ax, bp, 16
    and al, 0xE0                ; (bp >> 1) * 32
    xchg ax, si                 ; ESI = &V[l][0][kvh] (low 16 of KV_PTR is 0!)
    push esi                    ; save &V[l][0][kvh] for V loop
    sub si, -128                ; &K[l][0][kvh] = &V[l][0][kvh] + 128 (never wraps!)
.qk_t:
    mov bh, R_Q >> 8            ; BX = &Q[h], CL = HEAD_DIM (from set_att_dx / next_kv_t)
    fldz                        ; dot, sum
.qk_d:
    call fld_gs_fmul_bx_add
    loop .qk_d
    fmul dword [cs:c_inv_sqrt8]
    call f_exp                  ; exp(score), sum
    fadd st1, st0               ; sum += exp
    fstp dword [di]             ; R_ATT[t] = exp
    call next_kv_t
    jnz .qk_t

    ; 2. Fused softmax div + weighted sum of V
    pop esi                     ; &V[l][0][kvh]
    call set_att_dx
.v_t:
    fld dword [di]
    fdiv st0, st1               ; prob, sum
    mov bh, R_XB >> 8           ; BX = &R_XB[h], CL = HEAD_DIM (from set_att_dx / next_kv_t)
.v_mac:
    call fld_gs_esi
    fmul st0, st1
    test di, di                 ; DI == 0x7FFC (SF=0) on t=0, >= 0x8000 (SF=1) on t>0!
    jns .v_st
    fadd dword [bx]
.v_st:
    fstp dword [bx]
    add bx, 4
    loop .v_mac
    fstp st0                    ; pop prob
    call next_kv_t
    jnz .v_t
    fstp st0                    ; pop sum

    dec bp
    jns .att_h

    ; WO + residual directly into R_X
    pop esi                     ; wo[l]
    inc bh                      ; BX was 0x0000 (h=0 * 32) from att_tail -> 0x0100 = R_XB!
    call matmul_rx              ; R_X += wo * R_XB; DI = R_XB, ESI = rms_ffn[l]

    ; FFN: RMSNorm + W13
    call do_rmsnorm_matmul      ; R_HB = w13 * rmsnorm(R_X); BX = R_XB, ESI = w2[l]

    ; SiLU gating (BX: 0x0100 -> 0x0200 = R_HB, preserved for W2!)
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
    fstp dword [di]
    scasd
    loop .silu

    ; W2 + residual directly into R_X (BX is still R_HB!)
    call matmul_rx              ; R_X += w2 * R_HB; DI = R_XB, ESI = next layer

    dec byte [KV_PTR + 3]       ; 5 -> 4 -> 3 -> 2 -> 1 -> 0
    jnz .layer

    ; Final RMSNorm + LM head (lm_head immediately follows rms_final!)
    call do_rmsnorm_matmul      ; logits -> 0x0200..0x0A00, BX = 0x0100, DI = 0x0A00

    ; Greedy argmax backwards over logits[511..0]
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

    cmp dx, 2
    jbe $
    inc word [CUR_POS]
    jmp .gen_loop


; Pack do_rmsnorm_matmul + matmul + helpers cleanly to fill boot sector (510/510 B!)
do_rmsnorm_matmul:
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
    fdiv st0, st1
    fstp dword [di]
    scasd
    loop .norm
    fstp st0
    db 0x3D                     ; cmp ax, 0xFF31: swallows `xor di, di` on fallthrough!
matmul_rx:
    xor di, di
matmul:
    call fld_gs_esi             ; scale
    a32 gs lodsw                ; cols | (residual_flag << 8)
    xchg dx, ax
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
    fmul st0, st1
    test dh, dh
    jz .store
    fadd dword [di]
.store:
    fstp dword [di]
    scasd
    dec bp
    jnz .row
    fstp st0
    ret

set_att_dx:
    mov di, R_ATT
    mov dx, [CUR_POS]
    inc dx
    inc dx
    jmp short att_tail
next_kv_t:
    add esi, 256 - 32
    scasd
att_tail:
    imul bx, bp, 32
    mov cl, HEAD_DIM
    dec dx
    ret

fld_gs_esi:
    fld dword [gs:esi]
    a32 gs lodsd
    ret

c_inv_sqrt8:
    dd 0x3eb504f3               ; 1 / sqrt(8)

; Overlapped GDT descriptor + single 4GB flat data descriptor (entry 2, DPL=3)
; gdt_desc limit = last 2 bytes of c_inv_sqrt8 (0x3EB5 >= 23);
; byte 7 (base[31:24]) = 0x00 from byte 509 zero-pad before 0xAA55!
gdt_desc equ $ - 2
gdt:
    dw gdt - 16
    db 0, 0, 0
    db 0xF2, 0xCF

%assign bootsector_size $ - $$
%warning boot sector is bootsector_size bytes.
times 510 - ($ - $$) db 0
dw 0xAA55


;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; Stage 2                                                                    ;;
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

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

fld_gs_fmul_bx_add:
    call fld_gs_esi
fmul_bx_add:
    fmul dword [bx]
    add bx, 4
    faddp
    ret

_code_end:
%assign code_size _code_end - $$
%warning The total code is code_size bytes.
times 1024 - ($ - $$) db 0
