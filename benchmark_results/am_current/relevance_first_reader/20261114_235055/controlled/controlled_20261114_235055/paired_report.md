# Relevance-first reader E2E - 20261114_235055

> **Paired experiment.** Same frozen reader, same questions, product-path arms that differ only in current-pool allocation order. Questions: 20. `--limit 0`.

| field | value |
| --- | --- |
| code | `b40bb63 (dirty)` |
| reader | `qwen2.5:7b-instruct` |
| run | `controlled_20261114_235055` |
| questions | 20 |
| repeats | 3 |

## Headline

- accuracy (relevance vs off): 0.0% -> 5.0% (diff 95% CI [+0.0%, +15.0%])
- discordant pairs: off-only=0, on-only=1, McNemar exact p=1.0000 (not significant)
- accuracy (bound vs off): 0.0% -> 10.0% (diff 95% CI [+0.0%, +25.0%])
- discordant pairs: off-only=0, bound-only=2, McNemar exact p=0.4795 (not significant)
- accuracy (bound+prov vs off): 0.0% -> 15.0% (diff 95% CI [+0.0%, +30.0%])
- discordant pairs: off-only=0, bound+prov-only=3, McNemar exact p=0.2482 (not significant)
- accuracy (bound+window vs off): 0.0% -> 95.0% (diff 95% CI [+85.0%, +100.0%])
- discordant pairs: off-only=0, bound+window-only=19, McNemar exact p=0.0000 (significant)

## Per category

| category | n | off | on | bound | bound+prov | bound+window | on-only vs off | bound-only vs off | bound+prov-only vs off | bound+window-only vs off | p (off vs bound) | p (off vs bound+prov) | p (off vs bound+window) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| temporal_reasoning | 20 | 0.0% | 5.0% | 10.0% | 15.0% | 95.0% | 0 | 2 | 3 | 19 | 0.4795 | 0.2482 | 0.0000 |

## Answer flips

| question | category | off | on | bound | bound+prov | bound+window |
| --- | --- | --- | --- | --- | --- | --- |
| temporal_reasoning-00 | temporal_reasoning | X | X | X | X | OK |
| temporal_reasoning-02 | temporal_reasoning | X | X | OK | OK | OK |
| temporal_reasoning-03 | temporal_reasoning | X | X | X | X | OK |
| temporal_reasoning-04 | temporal_reasoning | X | X | X | X | OK |
| temporal_reasoning-05 | temporal_reasoning | X | X | X | X | OK |
| temporal_reasoning-06 | temporal_reasoning | X | X | X | X | OK |
| temporal_reasoning-07 | temporal_reasoning | X | X | X | X | OK |
| temporal_reasoning-08 | temporal_reasoning | X | X | X | X | OK |
| temporal_reasoning-09 | temporal_reasoning | X | X | X | X | OK |
| temporal_reasoning-10 | temporal_reasoning | X | X | OK | OK | OK |
| temporal_reasoning-11 | temporal_reasoning | X | X | X | X | OK |
| temporal_reasoning-12 | temporal_reasoning | X | X | X | X | OK |
| temporal_reasoning-13 | temporal_reasoning | X | X | X | X | OK |
| temporal_reasoning-14 | temporal_reasoning | X | X | X | X | OK |
| temporal_reasoning-15 | temporal_reasoning | X | X | X | X | OK |
| temporal_reasoning-16 | temporal_reasoning | X | OK | X | X | OK |
| temporal_reasoning-17 | temporal_reasoning | X | X | X | OK | OK |
| temporal_reasoning-18 | temporal_reasoning | X | X | X | X | OK |
| temporal_reasoning-19 | temporal_reasoning | X | X | X | X | OK |

