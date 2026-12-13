# sectorllm
>  The world's smallest llama2 inference engine

A complete Llama2 inference engine that fits in a single 512-byte boot sector (498 bytes of x86/x87 assembly in 16-bit real mode with an unreal-mode `GS` segment).
It boots directly from disk, loads a quantized model, and generates text before any operating system loads.

![image](image.png)

It can run the [stories260K](https://huggingface.co/karpathy/tinyllamas/blob/main/stories260K/readme.md) model, a tiny model trained on children's stories, with 260K parameters across 5 layers, 8 attention heads, and a vocabulary of 512 tokens.

## Running
```
make run
```

## Testing
```
make test
```

The Makefile downloads and quantizes the model as needed before building
`boot.img`.

To include a short QEMU boot smoke test:
```
RUN_QEMU_SMOKE=1 make test
```

To capture VGA text memory and compare the generated text:
```
make final-text
```

The screenshot and smoke-test Make targets use `QEMU_ACCEL=kvm:tcg` by default,
so QEMU uses KVM when available and falls back to TCG otherwise. Override this
with `QEMU_ACCEL`, for example:
```
make SHORT=1 QEMU_ACCEL=tcg screenshot
make QEMU_ACCEL=kvm:tcg screenshot
```

## How it works

The boot sector loads the model data from disk into high memory, then runs a full transformer forward pass for each token.

A python script (`quantize.py`) packs the model into a flat binary format with no lookup tables: RoPE `(sin, cos)` pairs (`freq_cis`) and 17-paragraph token entries (float32 embeddings plus NUL-terminated strings, with control tokens 0 and 1 swapped so BOS is token 0) sit at `FS` (`0x10000`), followed by contiguous layer-interleaved weights (`rms_att`, fused `wqkv`, `wo`, `rms_ffn`, fused `w13`, `w2`, ending at `rms_final` and int8-quantized `lm_head`) with `[f32 scale, u16 cols, u16 rows]` headers.

Inference runs in 80-bit/float32 x87 FPU arithmetic (`fsqrt` for RMSNorm, `f2xm1`/`fscale` for softmax `exp` and SiLU, and in-place residual accumulation in `matmul`). The CPU enters unreal mode (`GS` = 4 GB flat segment) so contiguous weights and the unquantized float32 KV cache are addressed directly without segment switching.

Sampling is done only via greedy argmax at the moment. There should be enough space for a fancier sampling technique, but the goal was to minimize space.

## Limitations
1. The code is written to be as golfed as possible, therefore performance and precision are not optimal.
2. The model architecture and prompt are hardcoded.

It could technically be possible to modify this to load a larger model (like stories15M), but this would require switching to protected mode (or possibly unreal mode).

## Contributing
If you are an assembly wizard and can find a way to shrink the binary size, please contribute!
The goal is to show what is possible in the least amount of bytes possible without cheating.
Don't forget to add your name to the code ;)

Cheating includes:
- self-decompression tricks
- moving inference logic to the python script
- Using LLMs
