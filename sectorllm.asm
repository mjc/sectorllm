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
%define R_QKV     0x0200    ; 384 bytes (Q=256, K=128, V=128)
%define R_XB2     0x0200    ; FP16.16[DIM], overlaps dead R_QKV

; Global State Variables
%define R_MAX     0x0100    ; dword, overlaps dead R_XB during logits
%define R_BEST    0x0104    ; word
%define W_PTR     0x07E4    ; word (current layer weight segment cursor)
%define CUR_LAYER 0x07E6    ; word (-LAYERS..-1 during layer loop, 0 otherwise)
%define CUR_POS   0x07E8    ; word

%define R_ATT     0x0800    ; FP16.16[SEQ], single head-local buffer


; Cache Segments (end-anchored for negative CUR_LAYER = -5..-1)
; KS/VS sit 0x300 paras above KC/VC ends so quant_kv_cache switches with sub dh, 3
%define KC_SEG     0x0840
%define KC_SEG_END (KC_SEG + LAYERS * 0x400)
%define KS_SEG_END (KC_SEG_END + 0x300)
%define VC_SEG     0x8600
%define VC_SEG_END (VC_SEG + LAYERS * 0x400)
%define VS_SEG_END (VC_SEG_END + 0x300)


;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; Boot sector                                                                ;;
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
entry:
    xchg sp, ax

    ; Load stage2 (1 sector)
    mov bh, 0x7E
    mov ax, 0x0201              ; AH=02 read, AL=1 sector
    mov cl, 2                   ; assume CH=0, sector 2
    int 0x13
    mov bp, MODEL_BASE          ; LUT segment
    mov fs, bp
    ; Build the DAP on the stack using zero registers that survive the CHS read.
    push 2
    push bp
    push es
    push 64
    push 0x10
    mov si, sp

    ; Load the model at 0x2000:0
    mov cl, 12
.load_model:
    mov ah, 0x42
    int 0x13
    add dword [si + 6], 0x00400800 ; add 64 to lba, 0x800 to segment
    loop .load_model

    ; Recover ES=0x8000 and BX=0 from the final DAP segment:offset pair.
    les bx, [si + 4]

start_inference:
    inc bx                      ; BOS = 1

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

    sub word [es:CUR_LAYER], LAYERS
    mov word [es:W_PTR], W_LAYERS

.layer:
    ; Normalize input before attention and project Q, K, V
    call do_rmsnorm_matmul      ; R_XB = rmsnorm(R_X), R_QKV = w_wqkv * R_XB

    ; Apply RoPE to Q and K in-place ((sin, cos) pairs), then quantize and cache KV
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
    push di
    scasd
    call q16_mul_esdi_ebp       ; x1 * sin
    pop di
    push eax
    call q16_load_mul_esdi      ; ebp = cos (SI+=4), eax = x0 * cos
    pop edx                     ; edx = x1 * sin
    sub eax, edx                ; new_x0 = x0*cos - x1*sin
    stosd                       ; store new_x0, DI += 4
    call q16_mul_esdi_ebp       ; x1 * cos
    add eax, ebx                ; new_x1 = x1*cos + x0*sin
    stosd                       ; store new_x1, DI += 4
    loop .rope_pair
    pop cx
    pop si
    loop .rope_head

    call quant_kv_cache

    ; Compute attention scores, softmax and weighted sum of V
    mov di, R_XB
    push di                     ; save R_XB for WO matmul
    xor ax, ax
    mov cl, DIM * 2
    rep stosw                   ; zero out R_XB
    mov bp, HEADS-1             ; bp = h (head index, HEADS-1..0)
.head_loop:
    call di_ratt_pos_count      ; DI = R_ATT, CX = CUR_POS + 1
.t_loop:
    push cx
    mov dx, KC_SEG_END - (R_ATT / 2)
    call call_set_seg_1024_jmp_get_kv_offset
    inc ah
    xchg ax, si                 ; SI = &Q[h]
    push bp
    xor ebp, ebp
.dot_loop:
    movsx edx, byte [bx]
    inc bx
    es lodsd
    imul edx
    add ebp, eax
    loop .dot_loop

    mov dx, KS_SEG_END - (R_ATT >> 4)
    call set_seg_128
    xchg eax, ebp
    pop bp
    mov esi, [di]
    call q16_mul_esi
    mov si, 23170
    call q16_mul_esi
    stosd
    pop cx
    loop .t_loop

    ; Softmax over R_ATT[0..CUR_POS]
    call di_ratt_pos_count
    xor si, si                  ; high word of ESI is 0 from scale_kt
.max:
    scasd
    cmovl eax, [es:di-4]
    loop .max

    call di_ratt_pos_count
.s_exp:
    push eax
    sub eax, [es:di]
    shr eax, 8
    and al, 0xFC
    mov bx, 0x7FC
    cmp ax, bx
    cmovb bx, ax
    mov eax, [fs:bx]
    add esi, eax
    stosd
    pop eax
    loop .s_exp

    ; Fused softmax division + V dequantization & weighted sum
    call di_ratt_pos_count
.v_loop:
    push cx
    mov dx, VS_SEG_END - (R_ATT >> 4)
    call set_seg_128
    mov eax, [es:di]
    mul dword [fs:0]
    div esi
    imul dword [di]
    call q16_shift
    push esi
    push eax
    mov dx, VC_SEG_END - (R_ATT / 2)
    call call_set_seg_1024_jmp_get_kv_offset
    pop edx
.v_mac:
    movsx eax, byte [bx]
    inc bx
    imul eax, edx
    add [es:si], eax
    lodsd
    loop .v_mac
    pop esi
    scasd
    pop cx
    loop .v_loop

    dec bp
    jns .head_loop

    ; Project attention output back to DIM + residual connection
    pop di                      ; R_XB
    mov bh, R_XB2 >> 8
    call do_matmul_vadd         ; R_X += w_wo * R_XB

    ; FFN: normalize + W13 up-projection
    call do_rmsnorm_matmul      ; R_XB = rmsnorm(R_X), R_HB = w_w13 * R_XB

    ; SiLU gating
    mov di, R_HB
    push di
    mov si, R_HB+HIDDEN*4
    mov cl, HIDDEN
.silu_lp:
    mov ax, [es:di+1]
    and al, 0xFC
    xchg ax, bx
    es lodsd
    imul dword [fs:bx + 0x1000]
    call q16_shift
    stosd
    loop .silu_lp
    xchg di, bx
    pop di

    ; Project back down to DIM + residual connection
    call do_matmul_vadd         ; R_X += w_w2 * R_HB

    inc word [es:CUR_LAYER]
    jnz .layer

    ; Final normalization (W_PTR now points to W_RMS_FINAL)
    call zero_di_do_rmsnorm     ; R_X = rmsnorm(R_X, w_rms_final), BX = 0x0100

    ; Greedy argmax over logits (511 down to 0)
    dec bl                      ; BX = 0x01FF = VOCAB - 1
.lm_loop:
    call set_ds_token_emb       ; DS = token[BX], SI = 0, DI = 0, CX = DIM
    xor ebp, ebp
.dot:
    lodsd
    imul dword [es:di]
    call q16_shift
    add ebp, eax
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


; Pack hot helpers in boot sector up to 510 bytes
do_matmul_vadd:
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

set_seg_1024:
    mov cl, 10
    db 0x3D
set_seg_128:
    mov cl, 7
.do_seg:
    mov ax, [es:CUR_LAYER]
    shl ax, cl
    add ax, dx
    mov ds, ax
    ret

call_set_seg_1024_jmp_get_kv_offset:
    call set_seg_1024
get_kv_offset:
    imul bx, di, 8
    imul cx, bp, 4
    and cl, 0x18
    add bx, cx
    imul ax, bp, 32
    inc ah
    mov si, ax
    mov cl, HEAD_DIM
    ret

_bootsector_end:
%assign bootsector_size _bootsector_end - $$
%warning boot sector is bootsector_size bytes.
times 510 - ($ - $$) db 0
dw 0xAA55


;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; Stage 2                                                                    ;;
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

di_ratt_pos_count:
    mov di, R_ATT
    mov cx, [es:CUR_POS]
    inc cx
    ret

q16_mul_esi:
    imul esi
    jmp short q16_shift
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
    call q16_shift
    add ebp, eax
    loop .sum

    shr ebp, DIM_LOG
    inc bp

    bsr ecx, ebp
    neg cl
    add cl, 48
    shr cl, 1
    xor eax, eax
    bts eax, ecx
    mov cl, 5
.nr:
    mov esi, eax
    mul eax
    call q16_shift
    call q16_mul_ebp
    neg eax
    add eax, 3*65536
    call q16_mul_esi
    shr eax, 1
    loop .nr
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
    lodsw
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

quant_kv_cache:
    xchg di, si                 ; DI = CUR_POS * 32 (left by RoPE)
    shr di, 3                   ; DI = CUR_POS * 4
    mov si, R_QKV + DIM*4
    mov ax, KS_SEG_END
    call .quant
    mov ax, VS_SEG_END
.quant:
    push ax
    mov cl, KV_DIM
    push si
    xor ebx, ebx
.max_lp:
    es lodsd
    cdq
    xor eax, edx
    sub eax, edx
    cmp ebx, eax
    cmovl ebx, eax
    loop .max_lp
    pop si

    xchg eax, ebx
    cdq
    mov cl, 127
    idiv ecx
    xchg ebp, eax

    pop dx
    call set_seg_128
    mov [di], bp

    sub dh, 3
    call set_seg_1024
    imul bx, di, 8
    mov cl, KV_DIM
.q_lp:
    es lodsd
    cdq
    idiv ebp
    mov [bx], al
    inc bx
    loop .q_lp
    ret

set_ds_token_emb:
    imul ax, bx, P_TOK_ENTRY
    add ax, W_TOKEN_EMB
    mov ds, ax
    xor si, si
    xor di, di
    mov cl, DIM
    ret

_code_end:
%assign code_size _code_end - $$
%warning The total code is code_size bytes.
times 1024-($-$$) db 0
