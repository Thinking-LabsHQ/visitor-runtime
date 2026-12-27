# visitor-runtime

The memory-write runtime: a llama.cpp shim that encodes facts stated in natural
conversation directly into a GGUF model's weights. No training, no gradient
descent, no external memory — the artifact itself becomes plastic.

## How it works

`vstrx.cpp` intercepts the forward pass. When the user states a personal fact
("remember that my dog's name is rex"), the extraction machinery identifies the
fact, generates probe frames, measures preactivation geometry across layers 23-27,
and writes key rows (gate) and value columns (down) into dead FFN capacity —
rows and columns that carry no existing knowledge. Writes are behaviorally
verified inside the same process: if recall fails verification, the write is
repaired or rejected. The ledger of everything written is stored inside the
GGUF artifact itself.

## Contents

- `vstrx.cpp` — the core: extraction, probe generation, key/value write machinery,
  write-verify-repair loop, consolidation, negative-fleet contrast, ledger I/O (~6200 lines)
- `vshim.cpp` / `vstrx.h` — shim layer and interface
- `build.sh` — builds the patched `libllama` against a llama.cpp source tree
- `gguf_rebrand.py` — GGUF metadata tooling

## Building

```
bash build.sh /path/to/llama.cpp /path/to/llama-bin output/libllama-vstrx.so
```

then replace `libllama.so` in your llama.cpp binary directory and boot with:

```
llama-server -m model.gguf \
  --override-kv general.architecture=str:qwen3 \
  --chat-template-kwargs '{"enable_thinking":false}'
```

## License

MIT. Built by ThinkingLabs.
