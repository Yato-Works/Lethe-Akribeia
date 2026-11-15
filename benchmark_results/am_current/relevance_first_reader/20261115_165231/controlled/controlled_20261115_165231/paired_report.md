# Relevance-first reader E2E - 20261115_165231

> **Paired experiment.** Same frozen reader, same questions, product-path arms that differ only in current-pool allocation order or in the recorded answer-side instruction. Questions: 20. `--limit 0`.

| field | value |
| --- | --- |
| code | `55f7909 (dirty)` |
| reader | `qwen2.5:7b-instruct` |
| run | `controlled_20261115_165231` |
| questions | 20 |
| repeats | 3 |

## Headline

- accuracy (relevance vs off): 0.0% -> 0.0% (diff 95% CI [+0.0%, +0.0%])
- discordant pairs: off-only=0, on-only=0, McNemar exact p=1.0000 (not significant)
- accuracy (bound vs off): 0.0% -> 0.0% (diff 95% CI [+0.0%, +0.0%])
- discordant pairs: off-only=0, bound-only=0, McNemar exact p=1.0000 (not significant)
- accuracy (bound+synth vs off): 0.0% -> 0.0% (diff 95% CI [+0.0%, +0.0%])
- discordant pairs: off-only=0, bound+synth-only=0, McNemar exact p=1.0000 (not significant)

## Per category

| category | n | off | on | bound | bound+synth | on-only vs off | bound-only vs off | bound+synth-only vs off | p (off vs bound) | p (off vs bound+synth) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reflection_reinterpretation | 20 | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 1.0000 | 1.0000 |

