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
;; Model layout                                                               ;;
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
%define MODEL_BASE 0x2002       ; Skip the header

; Sizes in paragraphs
%define P_LUT       0x180       ; 6144 bytes
%define P_TOKEN_EMB (VOCAB * DIM * 4 / 16)
%define P_RMS_ATT   (LAYERS * DIM * 4 / 16)
%define P_WQKV_Q    (LAYERS * DIM * (DIM + 2*KV_DIM) / 16)
%define P_WQKV_S    1
%define P_WO_Q      (LAYERS * DIM * DIM / 16)
%define P_WO_S      1
%define P_RMS_FFN   (LAYERS * DIM * 4 / 16)
%define P_W2_Q      (LAYERS * HIDDEN * DIM / 16)
%define P_W2_S      1
%define P_W13_Q     (LAYERS * DIM * 2 * HIDDEN / 16)
%define P_W13_S     1
%define P_RMS_FINAL (DIM * 4 / 16)
%define P_FREQ      (SEQ * (HEAD_DIM/2) * 2 * 4 / 16)

; Dynamic Segments
%define W_TOKEN_EMB (MODEL_BASE + P_LUT)
%define W_RMS_ATT   (W_TOKEN_EMB + P_TOKEN_EMB)
%define W_WQKV_Q    (W_RMS_ATT + P_RMS_ATT)
%define W_WQKV_S    (W_WQKV_Q + P_WQKV_Q)
%define W_WO_Q      (W_WQKV_S + P_WQKV_S)
%define W_WO_S      (W_WO_Q + P_WO_Q)
%define W_RMS_FFN   (W_WO_S + P_WO_S)
%define W_W2_Q      (W_RMS_FFN + P_RMS_FFN)
%define W_W2_S      (W_W2_Q + P_W2_Q)
%define W_W13_Q     (W_W2_S + P_W2_S)
%define W_W13_S     (W_W13_Q + P_W13_Q)
%define W_RMS_FINAL (W_W13_S + P_W13_S)
%define W_FREQ_CIS  (W_RMS_FINAL + P_RMS_FINAL)
%define VOCAB_PTR   (W_FREQ_CIS + P_FREQ)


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
%define CUR_LAYER 0x07E6    ; word (-LAYERS*16 .. -16, steps by +16 to 0)
%define CUR_POS   0x07E8    ; word

%define R_ATT     0x0800    ; FP16.16[SEQ], single head-local buffer (0x0800*32 == 0 mod 65536)

; Cache Segments (added to CUR_LAYER low byte 0xB0..0xF0 -> 0x10..0x50 / 0x11..0x51)
%define K_CACHE_SEG  0x60
%define V_CACHE_SEG  0x61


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
    dec ax                      ; PE=0
    mov cr0, eax

    ; Build DAP on the stack and load the model at 0x2000:0
    ; AX is 0x0010 right after exiting pmode (CR0 low word)!
    mov bp, 0x2000
    push 3                      ; start LBA = 3
    push bp                     ; target segment = 0x2000
    push es                     ; target offset = 0x0000
    push 64                     ; sector count
    push ax                     ; DAP size = 0x0010
    mov si, sp
    inc bp
    inc bp
    mov fs, bp                  ; FS = MODEL_BASE (0x2002)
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
    mov cx, TOKEN_COUNT
.gen_loop:
    push cx

    ; --- Forward pass (inlined) ---
    call set_ds_token_emb
    mov cx, DIM * 2
    rep movsw                   ; R_X = embedding[token], DI = R_XB, CX = 0

    mov word [es:CUR_LAYER], -LAYERS * 16

.layer:
    mov ax, W_RMS_ATT + LAYERS * 16
    call do_rmsnorm             ; R_XB = rmsnorm(R_X), DI = R_XB, BX = R_QKV

    mov ax, W_WQKV_S
    mov cl, 0x20
    call do_matmul              ; R_QKV = w_wqkv * R_XB

    ; --- Apply RoPE to Q and K in-place (inlined) ---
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
    mov ebp, [si+4]             ; ebp = sin
    mov eax, [es:di+4]          ; x1
    call q16_mul_ebp            ; x1 * sin
    push eax
    call q16_mul_esdi_ebp       ; x0 * sin
    xchg eax, ebx               ; ebx = x0 * sin
    lodsd                       ; eax = cos, SI += 4
    xchg eax, ebp               ; ebp = cos
    lodsd                       ; skip sin, SI += 4
    call q16_mul_esdi_ebp       ; x0 * cos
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

    mov ax, W_WO_S
    mov cl, 0x10
    mov di, R_XB
    call do_matmul_add_rx       ; R_X += w_wo * R_XB, DI = R_XB

    mov ax, W_RMS_FFN + LAYERS * 16
    call do_rmsnorm             ; R_XB = rmsnorm(R_X), DI = R_XB, BX = R_HB

    mov ax, W_W13_S
    mov cl, 0x56
    call do_matmul              ; R_HB = w_w13 * R_XB

    ; --- SiLU gating (inlined) ---
    mov di, R_HB
    push di
    mov si, R_HB + HIDDEN * 4
    mov cl, HIDDEN
.silu_lp:
    mov eax, [es:di]
    sar eax, 8
    and al, 0xFC
    xchg ax, bx
    es lodsd
    imul dword [fs:bx + 0x1000]
    call q16_shift
    stosd
    loop .silu_lp
    xchg di, bx
    pop di

    mov ax, W_W2_S
    mov cl, 0x2B
    call do_matmul_add_rx       ; R_X += w_w2 * R_HB, DI = R_XB

    add word [es:CUR_LAYER], 16
    jnz .layer

    ; Final normalization (CUR_LAYER == 0!)
    mov ax, W_RMS_FINAL
    call zero_di_do_rmsnorm     ; R_X = rmsnorm(R_X, w_rms_final)

    ; Greedy argmax over logits (511 down to 0; BX is 0x0100 after final rmsnorm!)
    dec bl                      ; BX = 0x01FF = VOCAB - 1
.lm_loop:
    call set_ds_token_emb
    xor ebp, ebp
    mov cl, DIM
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
    jbe halt_loop

    ; --- Print token BX (inlined, preserves BX) ---
    push VOCAB_PTR
    mov cx, bx
    xor si, si
    jmp short pt_after_sig

set_ds_token_emb:
    imul ax, bx, 16
    add ax, W_TOKEN_EMB
    mov ds, ax
    xor si, si
    xor di, di
    ret

set_att_cx:
    mov di, R_ATT
    mov cx, [es:CUR_POS]
    inc cx
    ret

%assign bootsector_size $ - $$
%warning boot sector is bootsector_size bytes.
times 510 - ($ - $$) db 0
dw 0xAA55

pt_after_sig:
    pop ds
.pt_next:
    lodsd                       ; skip int32 score
    mov ah, 0x0E
.pt_chr:
    lodsb
    test al, al
    jz .pt_end
    or cx, cx
    jnz .pt_chr
    int 0x10
    jmp .pt_chr
.pt_end:
    dec cx
    jns .pt_next

    inc word [es:CUR_POS]
    pop cx
    dec cx
    jnz start_inference.gen_loop
halt_loop:
    jmp $


zero_di_do_rmsnorm:
    xor di, di
do_rmsnorm:
    add ax, [es:CUR_LAYER]
    mov ds, ax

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
    ret


do_matmul:
    mov ds, ax
    xor si, si
    mov ebp, [si]
    imul dx, cx, 4
    imul cx, [es:CUR_LAYER]
    add ax, cx
    mov ds, ax
    xchg ax, dx
    mov cx, DIM
    cmp al, HIDDEN
    jne matmul
    xchg ax, cx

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
    ret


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
    mov al, [es:CUR_LAYER]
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


cache_kv:
    xchg di, si
    shr di, 3
    mov si, R_QKV + DIM * 4
    xor bp, bp
    mov dl, K_CACHE_SEG
    call .one
    inc dx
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


q16_mul_esdi_ebp:
    mov eax, [es:di]
q16_mul_ebp:
    imul ebp
q16_shift:
    shrd eax, edx, 16
    ret


q16_acc_ebp:
    call q16_shift
    add ebp, eax
    ret


; Overlapped GDT descriptor + single 4GB flat data descriptor (entry 2, DPL=3)
; gdt_desc limit = last 2 bytes of q16_acc_ebp (C5 C3 >= 0xC300 >= 23)
gdt_desc equ $ - 2
gdt:
    dw gdt - 16
    db 0, 0, 0
    db 0xF2, 0xCF

_code_end:
%assign code_size _code_end - $$
%warning The total code is code_size bytes.
times 1536-($-$$) db 0
