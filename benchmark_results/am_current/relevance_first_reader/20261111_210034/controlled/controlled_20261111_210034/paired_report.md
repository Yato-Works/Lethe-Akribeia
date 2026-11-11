# Relevance-first reader E2E - 20261111_210034

> **Paired experiment.** Same frozen reader, same questions, product-path arms that differ only in current-pool allocation order. Questions: 80. `--limit 0`.

| field | value |
| --- | --- |
| code | `6dc8b39 (dirty)` |
| reader | `qwen2.5:7b-instruct` |
| run | `controlled_20261111_210034` |
| questions | 80 |
| repeats | 1 |
| diversity | 0.6 |

## Headline

- accuracy (relevance vs off): 41.2% -> 42.5% (diff 95% CI [-13.8%, +16.2%])
- discordant pairs: off-only=18, on-only=19, McNemar exact p=1.0000 (not significant)
- accuracy (guarded vs off): 41.2% -> 21.2% (diff 95% CI [-32.5%, -7.5%])
- discordant pairs: off-only=23, diverse-only=7, McNemar exact p=0.0052 (significant)

## Per category

| category | n | off | on | diverse | on-only vs off | diverse-only vs off | p (off vs diverse) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstention | 20 | 35.0% | 60.0% | 30.0% | 4 | 3 | 1.0000 |
| distractor_resistance | 20 | 60.0% | 55.0% | 40.0% | 7 | 3 | 0.3428 |
| knowledge_updates | 20 | 70.0% | 55.0% | 15.0% | 12 | 1 | 0.0034 |
| reflection_reinterpretation | 20 | 0.0% | 0.0% | 0.0% | 0 | 0 | 1.0000 |

## Answer flips

| question | category | off | on | diverse |
| --- | --- | --- | --- | --- |
| knowledge_updates-00 | knowledge_updates | X | OK | X |
| knowledge_updates-02 | knowledge_updates | X | OK | OK |
| knowledge_updates-03 | knowledge_updates | OK | OK | X |
| knowledge_updates-04 | knowledge_updates | OK | X | OK |
| knowledge_updates-05 | knowledge_updates | OK | OK | X |
| knowledge_updates-06 | knowledge_updates | OK | OK | X |
| knowledge_updates-07 | knowledge_updates | OK | OK | X |
| knowledge_updates-08 | knowledge_updates | X | OK | X |
| knowledge_updates-10 | knowledge_updates | X | OK | X |
| knowledge_updates-11 | knowledge_updates | X | OK | X |
| knowledge_updates-12 | knowledge_updates | OK | X | X |
| knowledge_updates-13 | knowledge_updates | OK | X | X |
| knowledge_updates-14 | knowledge_updates | OK | X | X |
| knowledge_updates-15 | knowledge_updates | OK | X | X |
| knowledge_updates-16 | knowledge_updates | OK | OK | X |
| knowledge_updates-17 | knowledge_updates | OK | X | X |
| knowledge_updates-18 | knowledge_updates | OK | X | X |
| knowledge_updates-19 | knowledge_updates | OK | X | X |
| distractor_resistance-00 | distractor_resistance | X | OK | X |
| distractor_resistance-03 | distractor_resistance | OK | X | X |
| distractor_resistance-04 | distractor_resistance | OK | X | X |
| distractor_resistance-05 | distractor_resistance | OK | OK | X |
| distractor_resistance-06 | distractor_resistance | X | OK | X |
| distractor_resistance-07 | distractor_resistance | X | OK | OK |
| distractor_resistance-08 | distractor_resistance | X | X | OK |
| distractor_resistance-09 | distractor_resistance | X | OK | X |
| distractor_resistance-10 | distractor_resistance | X | OK | OK |
| distractor_resistance-12 | distractor_resistance | OK | X | X |
| distractor_resistance-13 | distractor_resistance | OK | X | X |
| distractor_resistance-14 | distractor_resistance | OK | X | OK |
| distractor_resistance-15 | distractor_resistance | OK | X | X |
| distractor_resistance-16 | distractor_resistance | X | OK | X |
| distractor_resistance-17 | distractor_resistance | OK | X | OK |
| distractor_resistance-19 | distractor_resistance | OK | OK | X |
| abstention-01 | abstention | OK | X | X |
| abstention-03 | abstention | X | OK | OK |
| abstention-04 | abstention | X | OK | X |
| abstention-05 | abstention | X | OK | OK |
| abstention-06 | abstention | X | OK | X |
| abstention-07 | abstention | X | OK | X |
| abstention-09 | abstention | OK | X | X |
| abstention-12 | abstention | OK | X | X |
| abstention-14 | abstention | OK | OK | X |
| abstention-15 | abstention | X | OK | X |
| abstention-17 | abstention | X | OK | X |
| abstention-19 | abstention | X | OK | OK |

