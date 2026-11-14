# Relevance-first reader E2E - 20261114_234255

> **Paired experiment.** Same frozen reader, same questions, product-path arms that differ only in current-pool allocation order. Questions: 20. `--limit 0`.

| field | value |
| --- | --- |
| code | `b40bb63 (dirty)` |
| reader | `qwen2.5:7b-instruct` |
| run | `controlled_20261114_234255` |
| questions | 20 |
| repeats | 3 |

## Headline

- accuracy (relevance vs off): 0.0% -> 5.0% (diff 95% CI [+0.0%, +15.0%])
- discordant pairs: off-only=0, on-only=1, McNemar exact p=1.0000 (not significant)
- accuracy (bound vs off): 0.0% -> 10.0% (diff 95% CI [+0.0%, +25.0%])
- discordant pairs: off-only=0, bound-only=2, McNemar exact p=0.4795 (not significant)

## Per category

| category | n | off | on | bound | on-only vs off | bound-only vs off | p (off vs bound) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| temporal_reasoning | 20 | 0.0% | 5.0% | 10.0% | 0 | 2 | 0.4795 |

## Answer flips

| question | category | off | on | bound |
| --- | --- | --- | --- | --- |
| temporal_reasoning-02 | temporal_reasoning | X | X | OK |
| temporal_reasoning-10 | temporal_reasoning | X | X | OK |
| temporal_reasoning-16 | temporal_reasoning | X | OK | X |

