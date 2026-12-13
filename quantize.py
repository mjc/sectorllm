"""Pack stories260K.bin + tok512.bin into the flat binary consumed by sectorllm.asm.

Changes vs upstream quantize.py:
  - Removed the 32-byte header, Q16.16 conversion (SCALE=65536), paragraph
    padding, and both 6 KB lookup tables (exp_lut, silu_lut); sectorllm.asm runs
    in x87 float32/80-bit arithmetic and computes exp() with f2xm1/fscale.
  - Placed RoPE freq_cis first at 0x10000 (FS:0x0000) in (sin, cos) order
    (upstream stored (cos, sin) near the end of the file).
  - Combined float32 token embeddings (256 B) and NUL-terminated 16-byte strings
    into fixed 17-paragraph (272 B) slots at 0x14000 for O(1) lookup (upstream
    stored a separate trailing tokenizer with scores that required linear scan).
  - Swapped control tokens 0 (<unk>) and 1 (<s> BOS) and cleared control strings
    0..2 to "" so BOS is token ID 0 (DX = 0 immediately after the disk load).
  - Interleaved layer weights in exact forward execution order (rms_att, wqkv,
    wo, rms_ffn, w13, w2, ending with rms_final and Q8 lm_head) for monotonic
    flat GS:ESI streaming instead of per-tensor real-mode segments.
  - Prefixed each Q8 matrix with [f32 scale, u8 cols, u16 rows] instead of a
    trailing Q16.16 scale so matmul reads tensor scale and shape directly from
    the stream (residual accumulation is determined purely in assembly).
  - Writes via a temp file + os.replace with a 1024-sector cap matching the
    boot sector's 16 * 64-sector disk load.
"""

import os
import struct
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_MODEL = os.path.join(ROOT, "models/stories260K.bin")
SRC_TOK   = os.path.join(ROOT, "models/tok512.bin")
DST       = os.path.join(ROOT, "models/stories260K_int.bin")
TOK_STR_BYTES = 16


def load_w(f, n):
    # Changed vs upstream: use np.fromfile directly instead of read()+frombuffer().copy().
    return np.fromfile(f, dtype=np.float32, count=n)


def quantize_q8(arr):
    # Changed vs upstream write_q8: keep float32 absmax/127 scale (no Q16.16 SCALE)
    # for direct x87 fmul in matmul.
    mx = float(np.max(np.abs(arr)))
    scale = np.float32(mx / 127.0)
    q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return q, float(scale)


def write_q8_layer(fout, q_layer, scale, rows, cols):
    # Changed vs upstream: prepend [f32 scale, u8 cols, u16 rows] before each
    # layer's int8 payload (upstream appended one Q16.16 scale after all 5 layers
    # and passed shape arguments in assembly registers).
    data = q_layer.tobytes()
    assert len(data) == rows * cols
    assert cols < 256
    fout.write(struct.pack("<fBH", scale, cols, rows))
    fout.write(data)


def load_tokenizer(path):
    # Changed vs upstream: discard unused BPE merge scores (only strings are needed
    # for greedy generation output).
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
    expected = {"dim": 64, "hidden": 172, "layers": 5, "heads": 8,
                "kv_heads": 4, "vocab": 512, "seq_len": 512}
    actual = {"dim": dim, "hidden": hidden, "layers": nl, "heads": nh,
              "kv_heads": nkv, "vocab": vocab, "seq_len": seq}
    mismatches = [f"{name}={actual[name]} (expected {value})"
                  for name, value in expected.items() if actual[name] != value]
    if mismatches:
        raise ValueError("Checkpoint geometry is incompatible with sectorllm.asm: "
                         + ", ".join(mismatches))
    hd, kvd = dim // nh, nkv * (dim // nh)

    tokens = load_tokenizer(SRC_TOK)
    assert len(tokens) == vocab, f"Tokenizer size mismatch: {len(tokens)} != {vocab}"

    with open(SRC_MODEL, "rb") as fin:
        fin.read(28)
        token_emb = load_w(fin, vocab * dim).reshape(vocab, dim)
        # Changed vs upstream: swap control tokens 0 (<unk>) and 1 (<s> BOS) so BOS
        # is token ID 0 (DX = 0 from `les dx, [si + 4]` after disk load, saving 1 B).
        token_emb[[0, 1]] = token_emb[[1, 0]]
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
        # A negative vocab header marks an untied checkpoint; its classifier follows
        # the RoPE arrays. Tied checkpoints use token_emb directly.
        classifier = load_w(fin, vocab * dim).reshape(vocab, dim) if vs < 0 else token_emb

    # Changed vs upstream: control-token IDs 0 and 1 are swapped in both the
    # embeddings and an untied classifier so the assembly's token remap is consistent.
    if vs < 0:
        classifier[[0, 1]] = classifier[[1, 0]]

    # Changed vs upstream: emit Q8 tied embeddings or the checkpoint's separate
    # classifier for lm_head, using the same int8 matmul path as layer weights.
    emb_q,  emb_s  = quantize_q8(classifier)
    wqkv_q, wqkv_s = quantize_q8(np.concatenate([wq, wk, wv], axis=1))
    wo_q,   wo_s   = quantize_q8(wo)
    w13_q,  w13_s  = quantize_q8(np.concatenate([w1, w3], axis=1))
    w2_q,   w2_s   = quantize_q8(w2)

    # Changed vs upstream: store (sin, cos) instead of (cos, sin) to match x87 RoPE's
    # stack order without an extra fxch.
    freq = np.empty(len(cos) + len(sin), dtype="<f4")
    freq[0::2], freq[1::2] = sin, cos

    # Changed vs upstream: write each run to its own temporary file and atomically
    # replace DST only after conversion and the size check succeed.
    fd, tmp_dst = tempfile.mkstemp(prefix=".stories260K_int.", suffix=".tmp",
                                   dir=os.path.dirname(DST))
    os.close(fd)
    try:
        with open(tmp_dst, "wb") as fout:
            # 0x10000..0x13FFF: freq_cis (16 KB at FS:0x0000; no header or LUTs before it)
            print(f"  {'freq_cis':<30}  f32  {len(freq):>8}  addr=0x{0x10000 + fout.tell():05X}")
            fout.write(freq.tobytes())
            assert fout.tell() == 0x4000

            # 0x14000..0x35FFF: 512 * 272 B (17 paragraphs/token: 256B f32 emb + 16B NUL str)
            # Replaces upstream's separate Q16.16 token_embedding_table and trailing tokenizer.
            print(f"  {'tok_table (emb+str)':<30}  blk  {vocab:>8}  addr=0x{0x10000 + fout.tell():05X}")
            for idx, s in enumerate(tokens):
                fout.write(token_emb[idx].astype("<f4").tobytes())
                # Suppress printing for control tokens 0..2 (<unk>, <s>, </s>).
                raw = b"" if idx <= 2 else s.encode("utf-8")
                slot = raw + b"\x00"
                assert len(slot) <= TOK_STR_BYTES, f"Token too long: {s!r}"
                fout.write(slot + b"\x00" * (TOK_STR_BYTES - len(slot)))
            assert fout.tell() == 0x26000

            # 0x36000..: layer-interleaved execution order (upstream grouped each tensor
            # across all 5 layers together and needed per-layer segment offsets in ASM).
            layers_addr = 0x10000 + fout.tell()
            print(f"  {'layers[0..4]':<30}  blk  {nl:>8}  addr=0x{layers_addr:05X}")
            for l in range(nl):
                fout.write(rms_att[l].astype("<f4").tobytes())
                write_q8_layer(fout, wqkv_q[l], wqkv_s, dim + 2 * kvd, dim)
                write_q8_layer(fout, wo_q[l], wo_s, dim, dim)
                fout.write(rms_ffn[l].astype("<f4").tobytes())
                write_q8_layer(fout, w13_q[l], w13_s, 2 * hidden, dim)
                write_q8_layer(fout, w2_q[l], w2_s, dim, hidden)

            # Trailing rms_final + Q8 lm_head immediately after layer 4's w2 so layer 4's
            # final `matmul_rx_and_norm` computes the logits with zero extra dispatch code.
            print(f"  {'rms_final':<30}  f32  {dim:>8}  addr=0x{0x10000 + fout.tell():05X}")
            fout.write(rms_final.astype("<f4").tobytes())

            print(f"  {'lm_head (Q8)':<30}  q8   {emb_q.size:>8}  addr=0x{0x10000 + fout.tell():05X}")
            write_q8_layer(fout, emb_q, emb_s, vocab, dim)

        size, orig = os.path.getsize(tmp_dst), os.path.getsize(SRC_MODEL)
        sectors = (size + 511) // 512
        print(f"\nOriginal: {orig//1024}KB  Output: {size//1024}KB  ({100*size//orig}% of original)")
        print(f"Total Sectors to load: {sectors} (max 1024)")
        # Guard against overflowing the boot sector's 16 * 64 = 1024-sector load (0x10000..0x8FFFF).
        assert sectors <= 1024
        os.replace(tmp_dst, DST)
    except Exception:
        if os.path.exists(tmp_dst):
            os.remove(tmp_dst)
        raise


if __name__ == "__main__":
    main()
