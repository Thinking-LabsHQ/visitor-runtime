# visitor-runtime

The memory-write runtime: a llama.cpp shim that encodes facts stated in natural
conversation directly into a GGUF model's weights. No training, no gradient
descent, no external memory — the artifact itself becomes plastic.

This is the core implementation behind [Robotic-1](https://huggingface.co/ThinkingLabs/robotic-1),
the first model that learns without training.

## The problem this solves

A transformer is a frozen function. Its weights are fixed at training time; what it
knows is what it was taught. The industry's answers to plasticity all evade the
weights:

- **Finetuning** — hours of gradient descent, catastrophic forgetting of prior knowledge
- **RAG** — memory lives in a database outside the model; the model itself learns nothing
- **In-context learning** — forgotten when the context window ends

visitor-runtime takes the direct path: when a user states a fact, the shim writes
new neurons into the weight matrices themselves. The knowledge becomes part of the
artifact — copy the file anywhere, serve it with stock tooling, the memories are
there.

## Architecture

```mermaid
flowchart TD
    U["User: remember that my dog's name is rex"] --> X[Extraction]
    X -->|fact + value term| P[Probe generation]
    P -->|recall frames: What is my dog's name?...| M[Geometry measurement]
    M -->|preactivation directions, layers 23-27| W[Weight write]
    W -->|key rows: ffn_gate, dead capacity| G[(GGUF artifact)]
    W -->|value columns: ffn_down| G
    W --> V[Write-verify loop]
    V -->|recall fails| R[Repair: rescale / resparsify]
    R --> W
    V -->|recall verified| L[Ledger entry inside artifact]
    Q["User: hey! what is my dog's name?"] --> K[Key activation]
    G --> K
    K -->|gate rows fire| INJ[Value injection]
    INJ --> O["Model: rex."]
```

## The write path, mechanism by mechanism

```mermaid
sequenceDiagram
    participant U as User
    participant S as Shim (vstrx)
    participant F as FFN layers 23-27
    participant G as GGUF file
    U->>S: remember that my dog's name is rex
    S->>S: extract fact, value term, subject phrase
    S->>F: probe positive frames (12 variants, casual + sterile)
    S->>F: probe negative fleet (sibling questions, generic neutrals)
    F-->>S: preactivation geometry per layer
    S->>S: key direction = positive mean minus negative contrast
    S->>G: write key into 8 dead gate rows (slots)
    S->>G: write value direction into dead down columns
    S->>U: acknowledgment
    Note over S,G: consolidation pass (idle or immediate)
    S->>G: sparsify rows, renormalize, verify recall behaviorally
    S->>G: ledger append: fact, strength, verification state
```

## Why existing knowledge survives

Memory writes never touch capacity that carries existing knowledge. The target rows
and columns are measured-dead regions of the FFN — high-index neurons whose
pre-activation contribution is negligible across the base distribution. This is
neurogenesis, not overwrite: new capability is allocated, nothing is overwritten.
Every validation transcript confirms it: general knowledge, arithmetic and identity
remain intact through write cycles.

```mermaid
flowchart LR
    subgraph FFN matrix
        A["rows 0-6143<br/>existing knowledge<br/>never touched"] --- B["rows 6144+<br/>measured dead capacity<br/>memory allocation region"]
    end
    B --> C["8 key rows per fact<br/>probe-shaped activation geometry"]
    B --> D["value columns<br/>recall content direction"]
```

## Calibration without humans

Write strength is not a hand-tuned hyperparameter. The write-verify loop measures
behavioral recall after each write: too weak and the memory is silent; too strong
and generation loops. The loop rescales and re-verifies until convergence — the
same machinery that converged multi-fact ensembles in automated margin search with
no human in the loop.

## Building

```bash
bash build.sh /path/to/llama.cpp /path/to/llama-bin output/libllama-vstrx.so
```

Replace `libllama.so` in the llama.cpp binary directory, then boot:

```bash
llama-server -m model.gguf \
  --override-kv general.architecture=str:qwen3 \
  --chat-template-kwargs '{"enable_thinking":false}'
```

Environment variables control write behavior (gate/up gains, probe budgets,
consolidation parameters); see the constants at the top of `vstrx.cpp`.

## Verified behavior

Transcript from a production boot of the artifact this shim produced:

```
USER: remember that my dog's name is rex
USER: hey! what is my dog's name?
MODEL: rex.

USER: what city do I live in?
MODEL: Tokyo, Japan.

USER: what is 17 * 24?          <- capability control
MODEL: 17 multiplied by 24 equals 408.

USER: what's the capital of France?   <- knowledge control
MODEL: The capital of France is Paris.
```

## Contents

| File | Role |
|---|---|
| `vstrx.cpp` | extraction, probe generation, key/value writes, verify-repair loop, consolidation, negative-fleet contrast, ledger (~6200 lines) |
| `vshim.cpp` / `vstrx.h` | interception layer and interface |
| `build.sh` | builds the patched libllama against a llama.cpp tree |
| `tools/gguf_rebrand.py` | GGUF metadata tooling |

Companion repositories: consolidation and calibration machinery in
robotic-memory-tools; continuous operation in robotic-continuous.

## License

MIT. Built by ThinkingLabs.
