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
;; Model parameters & memory map (DS = ES = 0x8000, FS = 0x2000, GS = 4GB)    ;;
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

; FS = 0x2000 (0x20000..0x2FFFF)
%define F_FREQ      0x0000      ; 16 KB: 512 * 4 * (sin, cos) f32
%define F_STR       0x4000      ;  8 KB: 512 * 16B NUL-terminated strings
%define F_EMB_SCALE 0x6000      ; f32 scale of token_emb Q8 block
%define F_EMB_Q     0x6008      ; 32 KB: 512 * 64 int8 token embeddings

; Flat physical addresses accessed via GS (4GB flat)
%define W_TOK_EMB   0x26000     ; token_emb Q8 matmul block (also LM head)
%define W_LAYERS    0x2E008     ; contiguous layers[0..4] + rms_final

; Scratch offsets in DS = ES = 0x8000
%define R_X         0x0000      ; float32[64]
%define R_XB        0x0100      ; float32[64]
%define R_QKV       0x0200      ; Q=0x0200, K=0x0300, V=0x0380 (overlaps R_HB)
%define R_HB        0x0200      ; float32[2*172]
%define R_ATT       0x0800      ; float32[512] (attention exp)
%define KV_PTR      0x1000      ; dword KV layer base (0x00500000..0x00100000)
%define CUR_POS     0x1004      ; word (physical 0x81004)
%define R_TMP       0x1008      ; word temp for int8->f32 fild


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
    mov fs, bp                  ; FS = 0x2000
    push 2                      ; LBA = 2 (right after 1024B engine image)
    push bp                     ; target segment = 0x2000
    push es                     ; target offset = 0x0000
    push DIM                    ; 64 sectors per read
    push ax                     ; DAP size = 0x0010
    mov si, sp
    mov cl, 12                  ; 12 * 64 = 768 sectors (384 KB)
.load:
    mov ah, 0x42
    int 0x13
    add dword [si + 6], 0x00400800
c_dim equ $ - 2                 ; literal word 0x0040 = 64 = DIM!
    loop .load

    ; DS = ES = 0x8000, DX = 0 (from final DAP segment:offset pair)
    les dx, [si + 4]
    push es
    pop ds

    inc dx                      ; DX = BOS (1)
    push TOKEN_COUNT + 1        ; 1 BOS + 300 generated tokens

.gen_loop:
    ; Print token string at FS:0x4000 + DX*16 (tokens 0..2 are empty "")
    imul si, dx, 16
    xor bx, bx                  ; BH = page 0
    mov ah, 0x0E
.pt:
    mov al, [fs:si + F_STR]
    inc si
    test al, al
    jz .pt_done
    int 0x10
    jmp short .pt
.pt_done:
    pop ax
    dec ax
    jz $
    push ax

    ; Dequantize emb[DX] from FS:F_EMB_Q + DX*64 into R_X (DI: 0 -> R_XB)
    fld dword [fs:F_EMB_SCALE]
    imul bx, dx, DIM
    xor di, di
    mov cl, DIM
.emb:
    mov al, [fs:bx + F_EMB_Q]
    call fild_al
    fmul st0, st1
    fstp dword [di]
    inc bx
    scasd
    loop .emb
    fstp st0                    ; DI == R_XB (0x0100)

    mov esi, W_LAYERS
    mov byte [KV_PTR + 2], 0x50 ; KV_PTR = 0x00500000 -> 0x00100000 (bytes 0,1,3 stay 0)

.layer:
    call do_rmsnorm_matmul      ; R_XB = rmsnorm(R_X), R_QKV = wqkv * R_XB; ESI -> wo
    push esi                    ; save wo pointer

    ; RoPE in-place on Q and K (12 heads, 4 pairs/head, FS:0 = freq_cis)
    mov di, R_QKV
    mov cl, HEADS + KV_HEADS
    imul si, [CUR_POS], 32
.rope_h:
    push si
    push cx
    mov cl, 4
.rope_p:
    fld dword [fs:si]           ; sin
    fld dword [fs:si + 4]       ; cos, sin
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
    add di, 8
    add si, 8
    loop .rope_p
    pop cx
    pop si
    loop .rope_h

    ; Cache K and V (256B contiguous [K(128B), V(128B)] at KV_PTR + pos*256)
    movzx ebx, si               ; SI = CUR_POS * 32 from RoPE
    shl ebx, 3                  ; CUR_POS * 256
    add ebx, [KV_PTR]
    mov si, R_QKV + DIM * 4     ; R_K (followed immediately by R_V)
    mov cl, 2 * KV_DIM
.cache:
    lodsd
    mov [gs:ebx], eax
    add bx, 4                   ; aligned to 256B slot so BX never wraps!
    loop .cache

    ; Zero R_XB and run multi-head attention
    mov di, R_XB
    xor ax, ax
    mov cl, DIM * 2
    rep stosw

    mov bp, HEADS - 1           ; h = 7..0
.att_h:
    ; 1. Fused QK dot + /sqrt(8) + exp + sum (no max pass needed in x87!)
    fldz                        ; st0 = sum = 0
    call set_att_cx             ; DI = R_ATT, CX = CUR_POS + 1
    mov esi, [KV_PTR]
    imul ax, bp, 16
    and al, 0xE0                ; (bp >> 1) * 32
    xchg ax, si                 ; ESI = &K[l][0][kvh] (low 16 of KV_PTR is 0!)
    push esi                    ; save &K[l][0][kvh] for V loop
.qk_t:
    push cx
    imul bx, bp, 32
    mov bh, R_QKV >> 8          ; BX = &Q[h]
    mov cx, HEAD_DIM
    fldz                        ; dot, sum
.qk_d:
    call fld_gs_esi
    fmul dword [bx]
    faddp
    add bx, 4
    loop .qk_d
    fmul dword [cs:c_inv_sqrt8]
    call f_exp                  ; exp(score), sum
    fadd st1, st0               ; sum += exp
    fstp dword [di]             ; R_ATT[t] = exp
    call next_kv_t
    pop cx
    loop .qk_t

    ; 2. Fused softmax div + weighted sum of V
    pop esi
    sub esi, -128               ; &V[l][0][kvh] = &K[l][0][kvh] + 128
    call set_att_cx
.v_t:
    push cx
    fld dword [di]
    fdiv st0, st1               ; prob, sum
    imul bx, bp, 32
    mov bh, R_XB >> 8           ; BX = &R_XB[h]
    mov cx, HEAD_DIM
.v_mac:
    call fld_gs_esi
    fmul st0, st1
    fadd dword [bx]
    fstp dword [bx]
    add bx, 4
    loop .v_mac
    fstp st0                    ; pop prob
    call next_kv_t
    pop cx
    loop .v_t
    fstp st0                    ; pop sum

    dec bp
    jns .att_h

    ; WO + residual directly into R_X (DI = 0 -> matmul accumulates into R_X!)
    pop esi                     ; wo[l]
    xor bl, bl                  ; BH is already R_XB >> 8 (1) from final head h=0!
    xor di, di
    call matmul                 ; R_X += wo * R_XB; DI = R_XB, ESI = rms_ffn[l]

    ; FFN: RMSNorm + W13
    call do_rmsnorm_matmul      ; R_HB = w13 * rmsnorm(R_X); ESI = w2[l]

    ; SiLU gating
    mov di, R_HB
    push di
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

    ; W2 + residual directly into R_X
    pop bx                      ; R_HB
    xor di, di
    call matmul                 ; R_X += w2 * R_HB; DI = R_XB, ESI = next layer

    sub byte [KV_PTR + 2], 0x10 ; 0x50 -> 0x40 -> 0x30 -> 0x20 -> 0x10 -> 0x00
    jnz .layer

    ; Final RMSNorm into R_XB (DI is already R_XB; leaves BX = R_XB, DI = 0x0200)
    call rmsnorm

    ; LM head via matmul (all 512 logits -> 0x0200..0x0A00, BX = R_XB, DI = 0x0200)
    mov esi, W_TOK_EMB
    call matmul

    ; Greedy argmax backwards over R_ATT[511..0]
    mov bx, VOCAB - 1
    fld dword [di - 4]          ; best = R_ATT[511]
.arg:
    sub di, 4
    fld dword [di]
    fcomi st0, st1
    jb .arg_skip
    mov dx, bx
    fxch
.arg_skip:
    fstp st0
    dec bx
    jns .arg
    fstp st0

    cmp dx, 2
    jbe $
    inc word [CUR_POS]
    jmp .gen_loop


; Pack hot helpers + GDT into boot sector (509 B; byte 509 zero-pad = GDT byte 7)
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

set_att_cx:
    mov di, R_ATT
    mov cx, [CUR_POS]
    inc cx
    ret

fld_gs_esi:
    fld dword [gs:esi]
    a32 gs lodsd
    ret

c_inv_sqrt8:
    dd 0x3eb504f3               ; 1 / sqrt(8)

; Overlapped GDT descriptor + single 4GB flat data descriptor (entry 2, DPL=3)
; gdt_desc limit = last 2 bytes of c_inv_sqrt8 (0x3EB5 >= 23)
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

next_kv_t:
    add esi, 256 - 32
    scasd
    ret

fild_al:
    cbw
    mov [R_TMP], ax
    fild word [R_TMP]
    ret

rmsnorm:
    xor bx, bx                  ; R_X
    mov cl, DIM
    fldz
.sum:
    fld dword [bx]
    fmul st0, st0
    faddp
    add bx, 4
    loop .sum
    fidiv word [cs:c_dim]       ; divide by DIM (64)
    fsqrt
    xor bx, bx                  ; R_X
    mov cl, DIM
.norm:
    fld dword [bx]
    fdiv st0, st1
    call fld_gs_esi
    fmulp
    fstp dword [di]
    scasd
    add bx, 4
    loop .norm
    fstp st0
    ret

do_rmsnorm_matmul:
    call rmsnorm
matmul:
    call fld_gs_esi             ; scale
    a32 gs lodsw                ; cols
    xchg dx, ax
    a32 gs lodsw                ; rows
    xchg bp, ax
.row:
    fldz
    mov cx, dx
    push bx
.dot:
    a32 gs lodsb
    call fild_al
    fmul dword [bx]
    add bx, 4
    faddp
    loop .dot
    pop bx
    fmul st0, st1
    cmp di, R_XB                ; if DI < R_XB (i.e. R_X), accumulate residual!
    jnc .store
    fadd dword [di]
.store:
    fstp dword [di]
    scasd
    dec bp
    jnz .row
    fstp st0
    ret

_code_end:
%assign code_size _code_end - $$
%warning The total code is code_size bytes.
times 1024 - ($ - $$) db 0
