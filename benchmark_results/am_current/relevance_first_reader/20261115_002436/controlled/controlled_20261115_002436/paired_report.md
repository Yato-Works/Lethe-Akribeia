# Relevance-first reader E2E - 20261115_002436

> **Paired experiment.** Same frozen reader, same questions, product-path arms that differ only in current-pool allocation order or in the recorded answer-side instruction. Questions: 20. `--limit 0`.

| field | value |
| --- | --- |
| code | `6843b35 (dirty)` |
| reader | `qwen2.5:7b-instruct` |
| run | `controlled_20261115_002436` |
| questions | 20 |
| repeats | 3 |
| answer instruction (joint) | `sha256:f6dbf1271809d44c` |
| answer instruction (common) | `sha256:8e314f003cee5cad` |

## Headline

- accuracy (relevance vs off): 0.0% -> 0.0% (diff 95% CI [+0.0%, +0.0%])
- discordant pairs: off-only=0, on-only=0, McNemar exact p=1.0000 (not significant)
- accuracy (bound vs off): 0.0% -> 0.0% (diff 95% CI [+0.0%, +0.0%])
- discordant pairs: off-only=0, bound-only=0, McNemar exact p=1.0000 (not significant)
- accuracy (bound+compose vs off): 0.0% -> 0.0% (diff 95% CI [+0.0%, +0.0%])
- discordant pairs: off-only=0, bound+compose-only=0, McNemar exact p=1.0000 (not significant)
- accuracy (bound+common vs off): 0.0% -> 0.0% (diff 95% CI [+0.0%, +0.0%])
- discordant pairs: off-only=0, bound+common-only=0, McNemar exact p=1.0000 (not significant)

## Per category

| category | n | off | on | bound | bound+compose | bound+common | on-only vs off | bound-only vs off | bound+compose-only vs off | bound+common-only vs off | p (off vs bound) | p (off vs bound+compose) | p (off vs bound+common) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reflection_reinterpretation | 20 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |

