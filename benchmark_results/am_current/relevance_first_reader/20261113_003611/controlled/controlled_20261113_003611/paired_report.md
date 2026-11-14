# Relevance-first reader E2E - 20261113_003611

> **Paired experiment.** Same frozen reader, same questions, product-path arms that differ only in current-pool allocation order. Questions: 120. `--limit 0`.

| field | value |
| --- | --- |
| code | `1b9bb45 (dirty)` |
| reader | `qwen2.5:7b-instruct` |
| run | `controlled_20261113_003611` |
| questions | 120 |
| repeats | 1 |

## Headline

- accuracy (relevance vs off): 36.7% -> 35.0% (diff 95% CI [-11.7%, +8.3%])
- discordant pairs: off-only=19, on-only=17, McNemar exact p=0.8676 (not significant)
- accuracy (bound vs off): 36.7% -> 50.0% (diff 95% CI [+7.5%, +19.2%])
- discordant pairs: off-only=0, bound-only=16, McNemar exact p=0.0000 (significant)
- accuracy (bridge vs off): 36.7% -> 65.8% (diff 95% CI [+20.8%, +37.5%])
- discordant pairs: off-only=0, bridge-only=35, McNemar exact p=0.0000 (significant)
- accuracy (bound+conflict vs off): 36.7% -> 52.5% (diff 95% CI [+10.0%, +22.5%])
- discordant pairs: off-only=0, bound+conflict-only=19, McNemar exact p=0.0000 (significant)

## Per category

| category | n | off | on | bound | bridge | bound+conflict | on-only vs off | bound-only vs off | bridge-only vs off | bound+conflict-only vs off | p (off vs bound) | p (off vs bridge) | p (off vs bound+conflict) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstention | 20 | 85.0% | 65.0% | 100.0% | 100.0% | 100.0% | 0 | 3 | 3 | 3 | 0.2482 | 0.2482 | 0.2482 |
| contradiction_handling | 20 | 0.0% | 0.0% | 0.0% | 0.0% | 15.0% | 0 | 0 | 0 | 3 | 1.0000 | 1.0000 | 0.2482 |
| distractor_resistance | 20 | 65.0% | 65.0% | 100.0% | 100.0% | 100.0% | 0 | 7 | 7 | 7 | 0.0156 | 0.0156 | 0.0156 |
| indirect_recall | 20 | 0.0% | 25.0% | 5.0% | 100.0% | 5.0% | 0 | 1 | 20 | 1 | 1.0000 | 0.0000 | 1.0000 |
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
| contradiction_handling-04 | contradiction_handling | X | X | X | X | OK |
| contradiction_handling-06 | contradiction_handling | X | X | X | X | OK |
| contradiction_handling-12 | contradiction_handling | X | X | X | X | OK |
| indirect_recall-00 | indirect_recall | X | X | X | OK | X |
| indirect_recall-01 | indirect_recall | X | OK | X | OK | X |
| indirect_recall-02 | indirect_recall | X | OK | X | OK | X |
| indirect_recall-03 | indirect_recall | X | OK | OK | OK | OK |
| indirect_recall-04 | indirect_recall | X | X | X | OK | X |
| indirect_recall-05 | indirect_recall | X | OK | X | OK | X |
| indirect_recall-06 | indirect_recall | X | X | X | OK | X |
| indirect_recall-07 | indirect_recall | X | X | X | OK | X |
| indirect_recall-08 | indirect_recall | X | X | X | OK | X |
| indirect_recall-09 | indirect_recall | X | X | X | OK | X |
| indirect_recall-10 | indirect_recall | X | X | X | OK | X |
| indirect_recall-11 | indirect_recall | X | X | X | OK | X |
| indirect_recall-12 | indirect_recall | X | X | X | OK | X |
| indirect_recall-13 | indirect_recall | X | X | X | OK | X |
| indirect_recall-14 | indirect_recall | X | X | X | OK | X |
| indirect_recall-15 | indirect_recall | X | X | X | OK | X |
| indirect_recall-16 | indirect_recall | X | X | X | OK | X |
| indirect_recall-17 | indirect_recall | X | X | X | OK | X |
| indirect_recall-18 | indirect_recall | X | X | X | OK | X |
| indirect_recall-19 | indirect_recall | X | OK | X | OK | X |
| distractor_resistance-00 | distractor_resistance | X | OK | OK | OK | OK |
| distractor_resistance-03 | distractor_resistance | OK | X | OK | OK | OK |
| distractor_resistance-04 | distractor_resistance | X | OK | OK | OK | OK |
| distractor_resistance-05 | distractor_resistance | X | OK | OK | OK | OK |
| distractor_resistance-06 | distractor_resistance | X | OK | OK | OK | OK |
| distractor_resistance-07 | distractor_resistance | OK | X | OK | OK | OK |
| distractor_resistance-08 | distractor_resistance | OK | X | OK | OK | OK |
| distractor_resistance-09 | distractor_resistance | X | OK | OK | OK | OK |
| distractor_resistance-10 | distractor_resistance | OK | X | OK | OK | OK |
| distractor_resistance-11 | distractor_resistance | X | OK | OK | OK | OK |
| distractor_resistance-15 | distractor_resistance | OK | X | OK | OK | OK |
| distractor_resistance-17 | distractor_resistance | OK | X | OK | OK | OK |
| distractor_resistance-19 | distractor_resistance | X | X | OK | OK | OK |
| abstention-01 | abstention | X | OK | OK | OK | OK |
| abstention-03 | abstention | X | X | OK | OK | OK |
| abstention-09 | abstention | OK | X | OK | OK | OK |
| abstention-13 | abstention | OK | X | OK | OK | OK |
| abstention-16 | abstention | OK | X | OK | OK | OK |
| abstention-17 | abstention | OK | X | OK | OK | OK |
| abstention-18 | abstention | OK | X | OK | OK | OK |
| abstention-19 | abstention | X | X | OK | OK | OK |

