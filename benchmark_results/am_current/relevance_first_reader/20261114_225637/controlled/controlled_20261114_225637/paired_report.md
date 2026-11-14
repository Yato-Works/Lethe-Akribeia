# Relevance-first reader E2E - 20261114_225637

> **Paired experiment.** Same frozen reader, same questions, product-path arms that differ only in current-pool allocation order. Questions: 100. `--limit 0`.

| field | value |
| --- | --- |
| code | `1b9bb45 (dirty)` |
| reader | `qwen2.5:7b-instruct` |
| run | `controlled_20261114_225637` |
| questions | 100 |
| repeats | 1 |

## Headline

- accuracy (relevance vs off): 45.0% -> 30.0% (diff 95% CI [-25.0%, -5.0%])
- discordant pairs: off-only=23, on-only=8, McNemar exact p=0.0107 (significant)
- accuracy (bound vs off): 45.0% -> 59.0% (diff 95% CI [+8.0%, +21.0%])
- discordant pairs: off-only=0, bound-only=14, McNemar exact p=0.0001 (significant)
- accuracy (bridge vs off): 45.0% -> 59.0% (diff 95% CI [+8.0%, +21.0%])
- discordant pairs: off-only=0, bridge-only=14, McNemar exact p=0.0001 (significant)
- accuracy (bound+conflict vs off): 45.0% -> 59.0% (diff 95% CI [+8.0%, +21.0%])
- discordant pairs: off-only=0, bound+conflict-only=14, McNemar exact p=0.0001 (significant)

## Per category

| category | n | off | on | bound | bridge | bound+conflict | on-only vs off | bound-only vs off | bridge-only vs off | bound+conflict-only vs off | p (off vs bound) | p (off vs bridge) | p (off vs bound+conflict) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstention | 20 | 75.0% | 20.0% | 100.0% | 100.0% | 100.0% | 0 | 5 | 5 | 5 | 0.0625 | 0.0625 | 0.0625 |
| contradiction_handling | 20 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| distractor_resistance | 20 | 80.0% | 75.0% | 100.0% | 100.0% | 100.0% | 0 | 4 | 4 | 4 | 0.1250 | 0.1250 | 0.1250 |
| knowledge_updates | 20 | 70.0% | 55.0% | 95.0% | 95.0% | 95.0% | 0 | 5 | 5 | 5 | 0.0625 | 0.0625 | 0.0625 |
| reflection_reinterpretation | 20 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |

## Answer flips

| question | category | off | on | bound | bridge | bound+conflict |
| --- | --- | --- | --- | --- | --- | --- |
| knowledge_updates-00 | knowledge_updates | X | OK | OK | OK | OK |
| knowledge_updates-01 | knowledge_updates | X | X | OK | OK | OK |
| knowledge_updates-02 | knowledge_updates | X | OK | OK | OK | OK |
| knowledge_updates-04 | knowledge_updates | OK | X | OK | OK | OK |
| knowledge_updates-08 | knowledge_updates | X | OK | X | X | X |
| knowledge_updates-10 | knowledge_updates | X | OK | OK | OK | OK |
| knowledge_updates-11 | knowledge_updates | X | OK | OK | OK | OK |
| knowledge_updates-12 | knowledge_updates | OK | X | OK | OK | OK |
| knowledge_updates-13 | knowledge_updates | OK | X | OK | OK | OK |
| knowledge_updates-14 | knowledge_updates | OK | X | OK | OK | OK |
| knowledge_updates-15 | knowledge_updates | OK | X | OK | OK | OK |
| knowledge_updates-17 | knowledge_updates | OK | X | OK | OK | OK |
| knowledge_updates-18 | knowledge_updates | OK | X | OK | OK | OK |
| knowledge_updates-19 | knowledge_updates | OK | X | OK | OK | OK |
| distractor_resistance-00 | distractor_resistance | X | OK | OK | OK | OK |
| distractor_resistance-03 | distractor_resistance | X | X | OK | OK | OK |
| distractor_resistance-05 | distractor_resistance | X | OK | OK | OK | OK |
| distractor_resistance-07 | distractor_resistance | OK | X | OK | OK | OK |
| distractor_resistance-08 | distractor_resistance | OK | X | OK | OK | OK |
| distractor_resistance-11 | distractor_resistance | X | OK | OK | OK | OK |
| distractor_resistance-15 | distractor_resistance | OK | X | OK | OK | OK |
| distractor_resistance-17 | distractor_resistance | OK | X | OK | OK | OK |
| abstention-01 | abstention | X | X | OK | OK | OK |
| abstention-02 | abstention | OK | X | OK | OK | OK |
| abstention-06 | abstention | OK | X | OK | OK | OK |
| abstention-07 | abstention | OK | X | OK | OK | OK |
| abstention-08 | abstention | OK | X | OK | OK | OK |
| abstention-09 | abstention | OK | X | OK | OK | OK |
| abstention-10 | abstention | X | X | OK | OK | OK |
| abstention-11 | abstention | X | X | OK | OK | OK |
| abstention-12 | abstention | OK | X | OK | OK | OK |
| abstention-13 | abstention | OK | X | OK | OK | OK |
| abstention-14 | abstention | OK | X | OK | OK | OK |
| abstention-15 | abstention | OK | X | OK | OK | OK |
| abstention-16 | abstention | OK | X | OK | OK | OK |
| abstention-17 | abstention | X | X | OK | OK | OK |
| abstention-18 | abstention | OK | X | OK | OK | OK |
| abstention-19 | abstention | X | X | OK | OK | OK |

