# Relevance-first reader E2E - 20261112_230841

> **Paired experiment.** Same frozen reader, same questions, product-path arms that differ only in current-pool allocation order. Questions: 80. `--limit 20`.

| field | value |
| --- | --- |
| code | `a9f00f5 (dirty)` |
| reader | `qwen2.5:7b-instruct` |
| run | `controlled_20261112_230841` |
| questions | 80 |
| repeats | 1 |

## Headline

- accuracy (relevance vs off): 53.8% -> 38.8% (diff 95% CI [-30.0%, -1.2%])
- discordant pairs: off-only=23, on-only=11, McNemar exact p=0.0576 (not significant)
- accuracy (bound vs off): 53.8% -> 73.8% (diff 95% CI [+11.2%, +28.7%])
- discordant pairs: off-only=0, bound-only=16, McNemar exact p=0.0000 (significant)

## Per category

| category | n | off | on | bound | on-only vs off | bound-only vs off | p (off vs bound) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstention | 20 | 70.0% | 35.0% | 100.0% | 0 | 6 | 0.0312 |
| distractor_resistance | 20 | 75.0% | 65.0% | 100.0% | 0 | 5 | 0.0625 |
| knowledge_updates | 20 | 70.0% | 55.0% | 95.0% | 0 | 5 | 0.0625 |
| reflection_reinterpretation | 20 | 0.0% | 0.0% | 0.0% | 0 | 0 | 1.0000 |

## Answer flips

| question | category | off | on | bound |
| --- | --- | --- | --- | --- |
| knowledge_updates-00 | knowledge_updates | X | OK | OK |
| knowledge_updates-01 | knowledge_updates | X | X | OK |
| knowledge_updates-02 | knowledge_updates | X | OK | OK |
| knowledge_updates-04 | knowledge_updates | OK | X | OK |
| knowledge_updates-08 | knowledge_updates | X | OK | X |
| knowledge_updates-10 | knowledge_updates | X | OK | OK |
| knowledge_updates-11 | knowledge_updates | X | OK | OK |
| knowledge_updates-12 | knowledge_updates | OK | X | OK |
| knowledge_updates-13 | knowledge_updates | OK | X | OK |
| knowledge_updates-14 | knowledge_updates | OK | X | OK |
| knowledge_updates-15 | knowledge_updates | OK | X | OK |
| knowledge_updates-17 | knowledge_updates | OK | X | OK |
| knowledge_updates-18 | knowledge_updates | OK | X | OK |
| knowledge_updates-19 | knowledge_updates | OK | X | OK |
| distractor_resistance-00 | distractor_resistance | X | OK | OK |
| distractor_resistance-03 | distractor_resistance | X | X | OK |
| distractor_resistance-05 | distractor_resistance | X | OK | OK |
| distractor_resistance-06 | distractor_resistance | X | OK | OK |
| distractor_resistance-07 | distractor_resistance | OK | X | OK |
| distractor_resistance-08 | distractor_resistance | OK | X | OK |
| distractor_resistance-09 | distractor_resistance | X | OK | OK |
| distractor_resistance-11 | distractor_resistance | OK | X | OK |
| distractor_resistance-15 | distractor_resistance | OK | X | OK |
| distractor_resistance-17 | distractor_resistance | OK | X | OK |
| distractor_resistance-18 | distractor_resistance | OK | X | OK |
| abstention-01 | abstention | X | OK | OK |
| abstention-03 | abstention | X | OK | OK |
| abstention-05 | abstention | OK | X | OK |
| abstention-06 | abstention | OK | X | OK |
| abstention-07 | abstention | X | X | OK |
| abstention-08 | abstention | OK | X | OK |
| abstention-09 | abstention | OK | X | OK |
| abstention-10 | abstention | X | X | OK |
| abstention-11 | abstention | OK | X | OK |
| abstention-12 | abstention | OK | X | OK |
| abstention-15 | abstention | OK | X | OK |
| abstention-16 | abstention | OK | X | OK |
| abstention-17 | abstention | X | X | OK |
| abstention-18 | abstention | OK | X | OK |
| abstention-19 | abstention | X | X | OK |

