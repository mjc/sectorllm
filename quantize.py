#!/usr/bin/env python3
"""
Output layout (loaded at 0x2000:0000):
  - exp_lut               (512 * 4 bytes, exp(-i/64) Q16.16)   @ FS:0x0000
  - silu_lut              (1024 * 4 bytes, silu(x) Q16.16)     @ FS:0x0800
  - freq_cis              (512 * 8 * 4 bytes, interleaved sin/cos Q16.16)
  - token_table           (512 * 272 bytes = 17 paras/token:
                            [64 * i32 embedding][u16 len, UTF-8 chars, zero-padded to 16B])
  - layers[0..4] in execution order:
      rms_att[l]  ([64 * i32 weights][u16 paras], para-padded)
      wqkv[l]     ([i32 scale, u16 cols, u16 rows][int8 weights][u16 paras], para-padded)
      wo[l]       ([i32 scale, u16 cols, u16 rows][int8 weights][u16 paras], para-padded)
      rms_ffn[l]  ([64 * i32 weights][u16 paras], para-padded)
      w13[l]      ([i32 scale, u16 cols, u16 rows][interleaved w1/w3 int8 weights][u16 paras], para-padded)
      w2[l]       ([i32 scale, u16 cols, u16 rows][int8 weights][u16 paras], para-padded)
  - rms_final_weight      ([64 * i32 weights][u16 paras], para-padded)
"""

import os, struct
import numpy as np

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
SRC_MODEL  = os.path.join(MODELS_DIR, "stories260K.bin")
SRC_TOK    = os.path.join(MODELS_DIR, "tok512.bin")
DST        = os.path.join(MODELS_DIR, "stories260K_int.bin")

SCALE = 65536
TOK_SLOT_BYTES = 16

def pad_to_paragraph(fout):
    rem = fout.tell() % 16
    if rem:
        fout.write(b"\x00" * (16 - rem))

def load_w(f, n):
    return np.frombuffer(f.read(n * 4), dtype=np.float32).copy()

def make_exp_lut(n=512):
    return np.round(np.exp(-np.arange(n) / 64.0) * SCALE).astype(np.int32)

def make_silu_lut(n=1024):
    x = np.arange(n) / 64.0 - 8.0
    return np.round(x / (1.0 + np.exp(-x)) * SCALE).astype(np.int32)

def to_fixed(w):
    return np.round(w.astype(np.float64) * SCALE).astype(np.int32)

def quantize_q8(w):
    flat = w.astype(np.float64)
    amax = max(np.max(np.abs(flat)), 1e-9)
    q = np.round(flat / amax * 127.0).clip(-127, 127).astype(np.int8)
    scale_q = int(np.round(amax / 127.0 * SCALE).astype(np.int32))
    return q, scale_q

def write_fixed(fout, w, name):
    fixed = to_fixed(w.flatten())
    offset = fout.tell()
    fout.write(fixed.tobytes())
    pad_to_paragraph(fout)
    print(f"  {name:<30}  i32  {fixed.size:>8}  seg=0x{0x2000 + offset // 16:04X}")

def write_token_table(fout, emb, tokens):
    offset = fout.tell()
    fixed = to_fixed(emb).reshape(len(tokens), -1)
    for i, s in enumerate(tokens):
        fout.write(fixed[i].tobytes())
        # Control tokens (0=<unk>, 1=BOS, 2=EOS) are non-printing
        encoded = b"" if i <= 2 else s.encode("utf-8")
        slot = struct.pack("<H", len(encoded)) + encoded
        assert len(slot) <= TOK_SLOT_BYTES, f"Token too long: {s!r}"
        fout.write(slot + b"\x00" * (TOK_SLOT_BYTES - len(slot)))
    pad_to_paragraph(fout)
    print(f"  {'token_table (emb+str)':<30}  blk  {len(tokens):>8}  seg=0x{0x2000 + offset // 16:04X}")

def write_rms(fout, w, name):
    start = fout.tell()
    fixed = to_fixed(w.flatten())
    data = fixed.tobytes()
    total_bytes = ((len(data) + 2 + 15) // 16) * 16
    paras = total_bytes // 16
    fout.write(data)
    fout.write(struct.pack("<H", paras))
    pad_to_paragraph(fout)
    assert fout.tell() - start == total_bytes
    print(f"  {name:<30}  rms  {fixed.size:>8}  seg=0x{0x2000 + start // 16:04X} (paras=0x{paras:X})")

def write_q8_layer(fout, q_layer, scale_q, rows, cols):
    start = fout.tell()
    data = q_layer.tobytes()
    assert len(data) == rows * cols
    total_bytes = ((8 + len(data) + 2 + 15) // 16) * 16
    paras = total_bytes // 16
    fout.write(struct.pack("<iHH", scale_q, cols, rows))
    fout.write(data)
    fout.write(struct.pack("<H", paras))
    pad_to_paragraph(fout)
    assert fout.tell() - start == total_bytes
    return paras

def load_tokenizer(path):
    tokens = []
    with open(path, "rb") as f:
        f.read(4)
        while chunk := f.read(8):
            if len(chunk) < 8:
                break
            _score, slen = struct.unpack("<fi", chunk)
            tokens.append(f.read(slen).decode("utf-8", errors="replace"))
    return tokens

def main():
    with open(SRC_MODEL, "rb") as f:
        dim, hidden, nl, nh, nkv, vs, seq = struct.unpack("<7i", f.read(28))
    vocab = abs(vs)
    hd, kvd = dim // nh, nkv * (dim // nh)

    tokens = load_tokenizer(SRC_TOK)
    assert len(tokens) == vocab, f"Tokenizer size mismatch: {len(tokens)} != {vocab}"

    with open(SRC_MODEL, "rb") as fin:
        fin.read(28)  # skip header
        token_emb = load_w(fin, vocab * dim)
        rms_att   = load_w(fin, nl * dim).reshape(nl, dim)
        wq        = load_w(fin, nl * dim * dim).reshape(nl, dim, dim)
        wk        = load_w(fin, nl * dim * kvd).reshape(nl, kvd, dim)
        wv        = load_w(fin, nl * dim * kvd).reshape(nl, kvd, dim)
        wo        = load_w(fin, nl * (nh * hd) * dim).reshape(nl, dim, dim)
        rms_ffn   = load_w(fin, nl * dim).reshape(nl, dim)
        w1        = load_w(fin, nl * hidden * dim).reshape(nl, hidden, dim)
        w2        = load_w(fin, nl * dim * hidden).reshape(nl, dim, hidden)
        w3        = load_w(fin, nl * hidden * dim).reshape(nl, hidden, dim)
        rms_final = load_w(fin, dim)
        cos       = load_w(fin, seq * (hd // 2))
        sin       = load_w(fin, seq * (hd // 2))

    # Quantize full tensors identically to upstream (global per-tensor scale)
    wqkv_q, wqkv_s = quantize_q8(np.concatenate([wq, wk, wv], axis=1))
    wo_q,   wo_s   = quantize_q8(wo)
    # Interleave (w1[i], w3[i]) rows so R_HB holds (gate[i], up[i]) pairs sequentially
    w13_q,  w13_s  = quantize_q8(np.stack([w1, w3], axis=2).reshape(nl, 2 * hidden, dim))
    w2_q,   w2_s   = quantize_q8(w2)

    # Interleave (sin, cos) pairs for RoPE
    freq = np.empty(len(cos) + len(sin), dtype=np.float32)
    freq[0::2], freq[1::2] = sin, cos

    with open(DST, "wb") as fout:
        for lut, label in [(make_exp_lut(512), "exp_lut"), (make_silu_lut(1024), "silu_lut")]:
            offset = fout.tell()
            fout.write(lut.tobytes())
            pad_to_paragraph(fout)
            print(f"  {label:<30}  i32  {len(lut):>8}  seg=0x{0x2000 + offset // 16:04X}")

        write_fixed(fout, freq, "freq_cis")
        write_token_table(fout, token_emb, tokens)

        layers_start = 0x2000 + fout.tell() // 16
        print(f"  {'layers[0..4]':<30}  blk  {nl:>8}  seg=0x{layers_start:04X}")
        for l in range(nl):
            write_rms(fout, rms_att[l], f"rms_att[{l}]")
            write_q8_layer(fout, wqkv_q[l], wqkv_s, dim + 2 * kvd, dim)
            wo_seg = 0x2000 + fout.tell() // 16
            print(f"    layer {l} wo @ seg=0x{wo_seg:04X} (hi=0x{wo_seg >> 8:02X})")
            write_q8_layer(fout, wo_q[l], wo_s, dim, dim)
            write_rms(fout, rms_ffn[l], f"rms_ffn[{l}]")
            write_q8_layer(fout, w13_q[l], w13_s, 2 * hidden, dim)
            write_q8_layer(fout, w2_q[l], w2_s, dim, hidden)

        write_rms(fout, rms_final, "rms_final_weight")

    size, orig = os.path.getsize(DST), os.path.getsize(SRC_MODEL)
    sectors = (size + 511) // 512
    print(f"\nOriginal: {orig//1024}KB  Output: {size//1024}KB  ({100*size//orig}% of original)")
    print(f"Total Sectors to load: {sectors} (max 768)")
    assert sectors <= 768

if __name__ == "__main__":
    main()
