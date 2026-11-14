# Relevance-first reader E2E - 20261114_232703

> **Paired experiment.** Same frozen reader, same questions, product-path arms that differ only in current-pool allocation order. Questions: 20. `--limit 0`.

| field | value |
| --- | --- |
| code | `1b9bb45 (dirty)` |
| reader | `qwen2.5:7b-instruct` |
| run | `controlled_20261114_232703` |
| questions | 20 |
| repeats | 3 |

## Headline

- accuracy (relevance vs off): 0.0% -> 0.0% (diff 95% CI [+0.0%, +0.0%])
- discordant pairs: off-only=0, on-only=0, McNemar exact p=1.0000 (not significant)
- accuracy (bound vs off): 0.0% -> 0.0% (diff 95% CI [+0.0%, +0.0%])
- discordant pairs: off-only=0, bound-only=0, McNemar exact p=1.0000 (not significant)
- accuracy (bound+conflict vs off): 0.0% -> 0.0% (diff 95% CI [+0.0%, +0.0%])
- discordant pairs: off-only=0, bound+conflict-only=0, McNemar exact p=1.0000 (not significant)

## Per category

| category | n | off | on | bound | bound+conflict | on-only vs off | bound-only vs off | bound+conflict-only vs off | p (off vs bound) | p (off vs bound+conflict) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| contradiction_handling | 20 | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 1.0000 | 1.0000 |

