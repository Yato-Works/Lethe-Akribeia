# Relevance-first reader E2E - 20261111_215024

> **Paired experiment.** Same frozen reader, same questions, product-path arms that differ only in current-pool allocation order. Questions: 80. `--limit 0`.

| field | value |
| --- | --- |
| code | `6dc8b39 (dirty)` |
| reader | `qwen2.5:7b-instruct` |
| run | `controlled_20261111_215024` |
| questions | 80 |
| repeats | 1 |

## Headline

- accuracy (relevance vs off): 53.8% -> 38.8% (diff 95% CI [-30.0%, -1.2%])
- discordant pairs: off-only=23, on-only=11, McNemar exact p=0.0576 (not significant)

## Per category

| category | n | off | on | off-only | on-only | p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| abstention | 20 | 70.0% | 35.0% | 9 | 2 | 0.0654 |
| distractor_resistance | 20 | 75.0% | 65.0% | 6 | 4 | 0.7518 |
| knowledge_updates | 20 | 70.0% | 55.0% | 8 | 5 | 0.5791 |
| reflection_reinterpretation | 20 | 0.0% | 0.0% | 0 | 0 | 1.0000 |

## Answer flips

| question | category | off | on |
| --- | --- | --- | --- |
| knowledge_updates-00 | knowledge_updates | X | OK |
| knowledge_updates-02 | knowledge_updates | X | OK |
| knowledge_updates-04 | knowledge_updates | OK | X |
| knowledge_updates-08 | knowledge_updates | X | OK |
| knowledge_updates-10 | knowledge_updates | X | OK |
| knowledge_updates-11 | knowledge_updates | X | OK |
| knowledge_updates-12 | knowledge_updates | OK | X |
| knowledge_updates-13 | knowledge_updates | OK | X |
| knowledge_updates-14 | knowledge_updates | OK | X |
| knowledge_updates-15 | knowledge_updates | OK | X |
| knowledge_updates-17 | knowledge_updates | OK | X |
| knowledge_updates-18 | knowledge_updates | OK | X |
| knowledge_updates-19 | knowledge_updates | OK | X |
| distractor_resistance-00 | distractor_resistance | X | OK |
| distractor_resistance-05 | distractor_resistance | X | OK |
| distractor_resistance-06 | distractor_resistance | X | OK |
| distractor_resistance-07 | distractor_resistance | OK | X |
| distractor_resistance-08 | distractor_resistance | OK | X |
| distractor_resistance-09 | distractor_resistance | X | OK |
| distractor_resistance-11 | distractor_resistance | OK | X |
| distractor_resistance-15 | distractor_resistance | OK | X |
| distractor_resistance-17 | distractor_resistance | OK | X |
| distractor_resistance-18 | distractor_resistance | OK | X |
| abstention-01 | abstention | X | OK |
| abstention-03 | abstention | X | OK |
| abstention-05 | abstention | OK | X |
| abstention-06 | abstention | OK | X |
| abstention-08 | abstention | OK | X |
| abstention-09 | abstention | OK | X |
| abstention-11 | abstention | OK | X |
| abstention-12 | abstention | OK | X |
| abstention-15 | abstention | OK | X |
| abstention-16 | abstention | OK | X |
| abstention-18 | abstention | OK | X |

