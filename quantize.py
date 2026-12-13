import os
import struct
import numpy as np

SRC_MODEL = "models/stories260K.bin"
SRC_TOK   = "models/tok512.bin"
DST       = "models/stories260K_int.bin"
TOK_STR_BYTES = 16


def load_w(f, n):
    return np.fromfile(f, dtype=np.float32, count=n)


def quantize_q8(arr):
    mx = float(np.max(np.abs(arr)))
    scale = np.float32(mx / 127.0)
    q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return q, float(scale)


def write_q8_layer(fout, q_layer, scale, rows, cols, residual=False):
    data = q_layer.tobytes()
    assert len(data) == rows * cols
    assert cols < 256
    cols_hdr = cols | (0x0100 if residual else 0)
    fout.write(struct.pack("<fHH", scale, cols_hdr, rows))
    fout.write(data)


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
        fin.read(28)
        token_emb = load_w(fin, vocab * dim).reshape(vocab, dim)
        # Swap control tokens 0 (<unk>) and 1 (<s> BOS) so BOS is token ID 0 (DX = 0 after DAP load)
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

    emb_q,  emb_s  = quantize_q8(token_emb)
    wqkv_q, wqkv_s = quantize_q8(np.concatenate([wq, wk, wv], axis=1))
    wo_q,   wo_s   = quantize_q8(wo)
    w13_q,  w13_s  = quantize_q8(np.concatenate([w1, w3], axis=1))
    w2_q,   w2_s   = quantize_q8(w2)

    freq = np.empty(len(cos) + len(sin), dtype="<f4")
    freq[0::2], freq[1::2] = sin, cos

    tmp_dst = DST + ".tmp"
    try:
        with open(tmp_dst, "wb") as fout:
            # 0x20000..0x23FFF: freq_cis (16 KB, FS:0x0000)
            print(f"  {'freq_cis':<30}  f32  {len(freq):>8}  addr=0x{0x20000 + fout.tell():05X}")
            fout.write(freq.tobytes())
            assert fout.tell() == 0x4000

            # 0x24000..0x45FFF: 512 * 272 B (17 paragraphs/token: 256B f32 emb + 16B NUL string)
            print(f"  {'tok_table (emb+str)':<30}  blk  {vocab:>8}  addr=0x{0x20000 + fout.tell():05X}")
            for idx, s in enumerate(tokens):
                fout.write(token_emb[idx].astype("<f4").tobytes())
                raw = b"" if idx <= 2 else s.encode("utf-8")
                slot = raw + b"\x00"
                assert len(slot) <= TOK_STR_BYTES, f"Token too long: {s!r}"
                fout.write(slot + b"\x00" * (TOK_STR_BYTES - len(slot)))
            assert fout.tell() == 0x26000

            layers_addr = 0x20000 + fout.tell()
            print(f"  {'layers[0..4]':<30}  blk  {nl:>8}  addr=0x{layers_addr:05X}")
            for l in range(nl):
                fout.write(rms_att[l].astype("<f4").tobytes())
                write_q8_layer(fout, wqkv_q[l], wqkv_s, dim + 2 * kvd, dim)
                write_q8_layer(fout, wo_q[l], wo_s, dim, dim, residual=True)
                fout.write(rms_ffn[l].astype("<f4").tobytes())
                write_q8_layer(fout, w13_q[l], w13_s, 2 * hidden, dim)
                write_q8_layer(fout, w2_q[l], w2_s, dim, hidden, residual=True)

            print(f"  {'rms_final':<30}  f32  {dim:>8}  addr=0x{0x20000 + fout.tell():05X}")
            fout.write(rms_final.astype("<f4").tobytes())

            print(f"  {'lm_head (Q8)':<30}  q8   {emb_q.size:>8}  addr=0x{0x20000 + fout.tell():05X}")
            write_q8_layer(fout, emb_q, emb_s, vocab, dim)

        size, orig = os.path.getsize(tmp_dst), os.path.getsize(SRC_MODEL)
        sectors = (size + 511) // 512
        print(f"\nOriginal: {orig//1024}KB  Output: {size//1024}KB  ({100*size//orig}% of original)")
        print(f"Total Sectors to load: {sectors} (max 896)")
        assert sectors <= 896
        os.replace(tmp_dst, DST)
    except Exception:
        if os.path.exists(tmp_dst):
            os.remove(tmp_dst)
        raise


if __name__ == "__main__":
    main()
