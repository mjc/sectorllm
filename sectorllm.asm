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
;; Model parameters                                                           ;;
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
%define DIM 64
%define DIM_LOG 6
%define HIDDEN 172
%define LAYERS 5
%define HEADS 8
%define KV_HEADS 4
%define VOCAB 512               ; Vocab size
%define SEQ 512                 ; Maximum input sequence length
%define HEAD_DIM (DIM / HEADS)
%define KV_DIM (KV_HEADS * HEAD_DIM)
%define TOKEN_COUNT 300         ; Maximum token count to generate


;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; Model layout (loaded at 0x2000:0000 = FS:0000)                             ;;
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
%define MODEL_BASE  0x2000

; Sizes in paragraphs
%define P_EXP_LUT   (512 * 4 / 16)                      ; 0x0080 (FS:0x0000)
%define P_SILU_LUT  (1024 * 4 / 16)                     ; 0x0100 (FS:0x0800)
%define P_FREQ      (SEQ * (HEAD_DIM/2) * 2 * 4 / 16)   ; 0x0400
%define P_TOK_ENTRY 17                                  ; 256B emb + 16B [u16 len][str]
%define P_TOKEN_EMB (VOCAB * P_TOK_ENTRY)               ; 0x2200
%define P_LAYER     (0x11 + 0x201 + 0x101 + 0x11 + 0x561 + 0x2B1)

; Dynamic Segments
%define W_FREQ_CIS  (MODEL_BASE + P_EXP_LUT + P_SILU_LUT)
%define W_TOKEN_EMB (W_FREQ_CIS + P_FREQ)
%define W_LAYERS    (W_TOKEN_EMB + P_TOKEN_EMB)
%define W_RMS_FINAL (W_LAYERS + LAYERS * P_LAYER)


;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; Scratch data (ES = 0x8000)                                                 ;;
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
%define R_X       0x0000    ; FP16.16[DIM]
%define R_XB      0x0100    ; FP16.16[DIM]
%define R_HB      0x0200    ; FP16.16[2*HIDDEN], overlaps dead R_QKV
%define R_QKV     0x0200    ; 512 bytes (Q=256, K=128, V=128)
%define R_XB2     0x0200    ; FP16.16[DIM], overlaps dead R_QKV

; Global State Variables
%define R_MAX     0x0100    ; dword, overlaps dead R_XB during logits
%define R_BEST    0x0104    ; word
%define W_PTR     0x07E6    ; word (current layer weight segment cursor)
%define CUR_POS   0x07E8    ; word

%define R_ATT     0x0800    ; FP16.16[SEQ], single head-local buffer (0x0800*32 == 0 mod 65536)

; KV cache bank offset added to W_PTR high byte (0x49, 0x54, 0x5F, 0x6A, 0x75)
%define K_CACHE_SEG  0
%define V_CACHE_SEG  1


;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; Boot sector                                                                ;;
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
entry:
    xchg sp, ax

    ; Load stage 2 (2 sectors at 0x0000:0x7E00)
    mov bh, 0x7E
    mov ax, 0x0202
    mov cl, 2
    int 0x13

    ; Enter unreal mode (GS = 4GB flat data segment via GDT entry 2, DPL=3)
    lgdt [gdt_desc]
    mov eax, cr0                ; 0x60000010 in QEMU/SeaBIOS
    inc ax                      ; PE=1, selector 0x0011 (index 2, RPL=1)
    mov cr0, eax
    mov gs, ax
    dec ax                      ; PE=0, AX = 0x0010
    mov cr0, eax

    ; Build DAP on the stack and load the model at 0x2000:0
    mov bp, MODEL_BASE
    push 3                      ; start LBA = 3
    push bp                     ; target segment = 0x2000
    push es                     ; target offset = 0x0000
    push 64                     ; sector count
    push ax                     ; DAP size = 0x0010
    mov si, sp
    mov fs, bp                  ; FS = MODEL_BASE (0x2000)
    mov cl, 12
.load_model:
    mov ah, 0x42
    int 0x13
    add dword [si + 6], 0x00400800
    loop .load_model

    ; Recover ES = 0x8000, BX = 0 from final DAP segment:offset pair
    les bx, [si + 4]

start_inference:
    inc bx                      ; BOS = 1
    push TOKEN_COUNT + 1        ; 1 BOS + 300 generated tokens
.gen_loop:
    ; Load embedding[BX] into R_X, leaving SI = 256 pointing at [u16 len][chars]
    call set_ds_token_emb
    rep movsd                   ; R_X = embedding[BX], SI = 256, DI = R_XB, CX = 0

    ; Print token BX (BOS has len=0 so it is skipped)
    lodsw                       ; AX = len
    xchg ax, cx                 ; CX = len
    jcxz .pt_done
    mov ah, 0x0E
.pt_chr:
    lodsb
    int 0x10
    loop .pt_chr
.pt_done:
    pop ax
    dec ax
    jz $                        ; halt after printing TOKEN_COUNT-th token (CUR_POS == 300)
    push ax

    mov word [es:W_PTR], W_LAYERS

.layer:
    call do_rmsnorm_matmul      ; R_XB = rmsnorm(R_X), R_QKV = w_wqkv * R_XB

    ; --- Apply RoPE to Q and K in-place (inlined, (sin, cos) pairs) ---
    mov di, R_QKV
    mov cl, HEADS + KV_HEADS
    imul si, [es:CUR_POS], 32
    push W_FREQ_CIS
    pop ds
.rope_head:
    push si
    push cx
    mov cl, 4
.rope_pair:
    call q16_load_mul_esdi      ; ebp = sin (SI+=4), eax = x0 * sin
    xchg eax, ebx               ; ebx = x0 * sin
    mov eax, [es:di+4]          ; x1
    call q16_mul_ebp            ; x1 * sin
    push eax
    call q16_load_mul_esdi      ; ebp = cos (SI+=4), eax = x0 * cos
    pop edx                     ; edx = x1 * sin
    sub eax, edx                ; new_x0 = x0*cos - x1*sin
    stosd                       ; [es:di] = new_x0, DI += 4
    call q16_mul_esdi_ebp       ; x1 * cos
    add eax, ebx                ; new_x1 = x1*cos + x0*sin
    stosd                       ; [es:di] = new_x1, DI += 4
    loop .rope_pair
    pop cx
    pop si
    loop .rope_head

    ; --- Cache K and V (uses SI = CUR_POS * 32 from RoPE!) ---
    call cache_kv               ; returns with BP = 0, CX = 0

    ; --- Multi-head grouped-query attention (inlined) ---
    mov di, R_XB
    mov cl, DIM * 2
    xor ax, ax
    rep stosw                   ; clear R_XB; BP is still 0 from cache_kv!

.att_head:
    ; 1. QK dot products
    call set_att_cx
.t_loop:
    push cx
    mov dx, (R_QKV & 0xFF00) | K_CACHE_SEG
    call get_kv_ptr             ; ESI = K[t][kvh], BX = &Q[h], CX = HEAD_DIM
    push bp
    xor ebp, ebp
.dot_loop:
    a32 gs lodsd
    imul dword [es:bx]
    call q16_acc_ebp
    add bx, 4
    loop .dot_loop
    xchg eax, ebp
    pop bp

    mov cx, 23170               ; ECX high word is 0 (from bsr in inv_sqrt)
    imul ecx
    call q16_shift
    stosd                       ; R_ATT[t] = a_t, DI += 4
    pop cx
    loop .t_loop

    ; 2. Softmax over R_ATT[0..CUR_POS]
    call set_att_cx
.max:
    scasd
    cmovl eax, [es:di-4]
    loop .max

    call set_att_cx
    xor esi, esi
.s_exp:
    push eax
    sub eax, [es:di]
    shr eax, 8
    and al, 0xFC
    mov bx, 2044
    cmp bx, ax
    cmova bx, ax
    mov eax, [fs:bx]
    add esi, eax
    stosd
    pop eax
    loop .s_exp

    call set_att_cx
.s_div:
    mov eax, [es:di]
    cdq
    ror eax, 16
    xchg ax, dx
    div esi
    stosd
    loop .s_div

    ; 3. Weighted sum of V
    call set_att_cx
.v_loop:
    push cx
    mov dx, (R_XB & 0xFF00) | V_CACHE_SEG
    call get_kv_ptr             ; ESI = V[t][kvh], BX = &R_XB[h], CX = HEAD_DIM
    push bp
    mov ebp, [es:di]
.v_mac:
    a32 gs lodsd
    call q16_mul_ebp
    add [es:bx], eax
    add bx, 4
    loop .v_mac
    pop bp
    scasd
    pop cx
    loop .v_loop

    inc bp
    cmp bp, HEADS
    jne .att_head               ; BX = R_XB2 (0x0200) after h=7!

    mov di, R_XB
    call do_matmul_add_rx       ; R_X += w_wo * R_XB, DI = R_XB

    call do_rmsnorm_matmul      ; R_XB = rmsnorm(R_X), R_HB = w_w13 * R_XB

    ; --- SiLU gating (inlined; interleaved (gate[i], up[i]) pairs in R_HB) ---
    mov si, R_HB
    mov di, si
    push di
    mov cl, HIDDEN
.silu_lp:
    es lodsd                    ; gate[i]
    sar eax, 8
    and al, 0xFC
    xchg ax, bx
    es lodsd                    ; up[i]
    imul dword [fs:bx + 0x1000]
    call q16_shift
    stosd
    loop .silu_lp
    xchg di, bx
    pop di

    call do_matmul_add_rx       ; R_X += w_w2 * R_HB, DI = R_XB

    cmp byte [es:W_PTR + 1], W_RMS_FINAL >> 8
    jne .layer

    ; Final normalization (W_PTR now points to W_RMS_FINAL!)
    call zero_di_do_rmsnorm     ; R_X = rmsnorm(R_X, w_rms_final)

    ; Greedy argmax over logits (511 down to 0; BX is 0x0100 after final rmsnorm!)
    dec bl                      ; BX = 0x01FF = VOCAB - 1
.lm_loop:
    call set_ds_token_emb       ; DS = token[BX], SI = 0, DI = 0, CX = DIM
    xor ebp, ebp
.dot:
    lodsd
    imul dword [es:di]
    call q16_acc_ebp
    scasd
    loop .dot

    cmp ebp, [es:di]            ; DI == 0x0100 == R_MAX
    jle .skip_max
    xchg eax, ebp
    stosd
    xchg ax, bx
    stosw
    xchg ax, bx
.skip_max:
    dec bx
    jns .lm_loop

    mov bx, [es:di + R_BEST - R_MAX]
    cmp bx, 2
    jbe $

    inc word [es:CUR_POS]
    jmp .gen_loop


; Pack subroutines into remaining boot-sector space up to 510 bytes (exact 510/510):
do_matmul_add_rx:
    call do_matmul
vadd_rx:
    dec bh
    xchg si, bx
    xor di, di
    mov cl, DIM
.lp:
    es lodsd
    add [es:di], eax
    scasd
    loop .lp
    ret

get_kv_ptr:
    mov al, [es:W_PTR + 1]
    add al, dl
    cbw
    shl eax, 16
    imul bx, bp, 32
    mov bh, dh
    imul ax, bp, 16
    and al, 0x60
    imul cx, di, 32
    add ax, cx
    xchg eax, esi
    mov cx, HEAD_DIM
    ret

q16_acc_ebp:
    call q16_shift
    add ebp, eax
    ret

%assign bootsector_size $ - $$
%warning boot sector is bootsector_size bytes.
times 510 - ($ - $$) db 0
dw 0xAA55


;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; Stage 2                                                                    ;;
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

zero_di_do_rmsnorm:
    xor di, di
do_rmsnorm:
    mov ds, [es:W_PTR]

rmsnorm:
    xor ebp, ebp
    mov cl, DIM
    xor si, si
    push si
.sum:
    es lodsd
    imul eax
    call q16_acc_ebp
    loop .sum

    ; ss = (sum / DIM) + epsilon
    shr ebp, DIM_LOG
    inc bp

    ; Inline inv_sqrt: EBP = 1 / sqrt(EBP)
    bsr ecx, ebp
    neg cl
    add cl, 48
    shr cl, 1
    xor eax, eax
    bts eax, ecx
    mov cl, 5
.isqrt_lp:
    mov esi, eax
    mul eax
    call q16_shift
    call q16_mul_ebp
    neg eax
    add eax, 3*65536
    mul esi
    call q16_shift
    shr eax, 1
    loop .isqrt_lp
    xchg eax, ebp

    pop si
    mov cl, DIM
.norm:
    es lodsd
    call q16_mul_ebp
    imul dword [si-4]
    call q16_shift
    stosd
    loop .norm
    mov bx, di
    mov di, si
advance_w_ptr:
    lodsw                       ; trailing uint16 paras
    add [es:W_PTR], ax
    ret


do_rmsnorm_matmul:
    call do_rmsnorm
do_matmul:
    mov ds, [es:W_PTR]
    xor si, si
    lodsd                       ; scale
    xchg eax, ebp
    lodsw                       ; cols
    xchg ax, cx
    lodsw                       ; rows

matmul:
.row:
    push ax
    push cx
    push di
    push bx
    xor ebx, ebx
.dot:
    lodsb
    cbw
    cwde
    imul dword [es:di]
    scasd
    add ebx, eax
    loop .dot
    xchg eax, ebx
    call q16_mul_ebp
    pop di
    stosd
    mov bx, di
    pop di
    pop cx
    pop ax
    dec ax
    jnz .row
    jmp short advance_w_ptr


set_ds_token_emb:
    imul ax, bx, P_TOK_ENTRY
    add ax, W_TOKEN_EMB
    mov ds, ax
    xor si, si
    xor di, di
    mov cx, DIM
    ret


cache_kv:
    xchg di, si
    shr di, 3
    mov si, R_QKV + DIM * 4
    xor bp, bp
    xor dl, dl                  ; K_CACHE_SEG = 0
    call .one
    inc dx                      ; V_CACHE_SEG = 1
.one:
    push si
    call get_kv_ptr
    xchg ebx, esi
    pop si
    mov cl, KV_DIM
.lp:
    es lodsd
    mov [gs:ebx], eax
    add bx, 4
    loop .lp
    ret


q16_load_mul_esdi:
    lodsd
    xchg eax, ebp
q16_mul_esdi_ebp:
    mov eax, [es:di]
q16_mul_ebp:
    imul ebp
q16_shift:
    shrd eax, edx, 16
    ret


set_att_cx:
    mov di, R_ATT
    mov cx, [es:CUR_POS]
    inc cx
    ret


; Overlapped GDT descriptor + single 4GB flat data descriptor (entry 2, DPL=3)
; gdt_desc limit = last 2 bytes of set_att_cx (41 C3 >= 0xC300 >= 23)
gdt_desc equ $ - 2
gdt:
    dw gdt - 16
    db 0, 0, 0
    db 0xF2, 0xCF

_code_end:
%assign code_size _code_end - $$
%warning The total code is code_size bytes.
times 1536-($-$$) db 0
