# Relevance-first reader E2E - 20261113_000158

> **Paired experiment.** Same frozen reader, same questions, product-path arms that differ only in current-pool allocation order. Questions: 100. `--limit 0`.

| field | value |
| --- | --- |
| code | `fea54fc (dirty)` |
| reader | `qwen2.5:7b-instruct` |
| run | `controlled_20261113_000158` |
| questions | 100 |
| repeats | 1 |

## Headline

- accuracy (relevance vs off): 48.0% -> 44.0% (diff 95% CI [-15.0%, +7.0%])
- discordant pairs: off-only=18, on-only=14, McNemar exact p=0.5959 (not significant)
- accuracy (bound vs off): 48.0% -> 60.0% (diff 95% CI [+6.0%, +19.0%])
- discordant pairs: off-only=0, bound-only=12, McNemar exact p=0.0005 (significant)
- accuracy (bridge vs off): 48.0% -> 78.0% (diff 95% CI [+21.0%, +39.0%])
- discordant pairs: off-only=0, bridge-only=30, McNemar exact p=0.0000 (significant)

## Per category

| category | n | off | on | bound | bridge | on-only vs off | bound-only vs off | bridge-only vs off | p (off vs bound) | p (off vs bridge) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstention | 20 | 70.0% | 50.0% | 100.0% | 100.0% | 0 | 6 | 6 | 0.0312 | 0.0312 |
| distractor_resistance | 20 | 100.0% | 85.0% | 100.0% | 100.0% | 0 | 0 | 0 | 1.0000 | 1.0000 |
| indirect_recall | 20 | 0.0% | 30.0% | 5.0% | 95.0% | 0 | 1 | 19 | 1.0000 | 0.0000 |
| knowledge_updates | 20 | 70.0% | 55.0% | 95.0% | 95.0% | 0 | 5 | 5 | 0.0625 | 0.0625 |
| reflection_reinterpretation | 20 | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 1.0000 | 1.0000 |

## Answer flips

| question | category | off | on | bound | bridge |
| --- | --- | --- | --- | --- | --- |
| knowledge_updates-00 | knowledge_updates | X | OK | OK | OK |
| knowledge_updates-01 | knowledge_updates | X | X | OK | OK |
| knowledge_updates-02 | knowledge_updates | X | OK | OK | OK |
| knowledge_updates-04 | knowledge_updates | OK | X | OK | OK |
| knowledge_updates-08 | knowledge_updates | X | OK | X | X |
| knowledge_updates-10 | knowledge_updates | X | OK | OK | OK |
| knowledge_updates-11 | knowledge_updates | X | OK | OK | OK |
| knowledge_updates-12 | knowledge_updates | OK | X | OK | OK |
| knowledge_updates-13 | knowledge_updates | OK | X | OK | OK |
| knowledge_updates-14 | knowledge_updates | OK | X | OK | OK |
| knowledge_updates-15 | knowledge_updates | OK | X | OK | OK |
| knowledge_updates-17 | knowledge_updates | OK | X | OK | OK |
| knowledge_updates-18 | knowledge_updates | OK | X | OK | OK |
| knowledge_updates-19 | knowledge_updates | OK | X | OK | OK |
| indirect_recall-00 | indirect_recall | X | X | X | OK |
| indirect_recall-01 | indirect_recall | X | OK | X | OK |
| indirect_recall-02 | indirect_recall | X | OK | X | OK |
| indirect_recall-03 | indirect_recall | X | X | OK | X |
| indirect_recall-04 | indirect_recall | X | X | X | OK |
| indirect_recall-05 | indirect_recall | X | OK | X | OK |
| indirect_recall-06 | indirect_recall | X | X | X | OK |
| indirect_recall-07 | indirect_recall | X | X | X | OK |
| indirect_recall-08 | indirect_recall | X | X | X | OK |
| indirect_recall-09 | indirect_recall | X | OK | X | OK |
| indirect_recall-10 | indirect_recall | X | X | X | OK |
| indirect_recall-11 | indirect_recall | X | X | X | OK |
| indirect_recall-12 | indirect_recall | X | X | X | OK |
| indirect_recall-13 | indirect_recall | X | X | X | OK |
| indirect_recall-14 | indirect_recall | X | X | X | OK |
| indirect_recall-15 | indirect_recall | X | OK | X | OK |
| indirect_recall-16 | indirect_recall | X | X | X | OK |
| indirect_recall-17 | indirect_recall | X | X | X | OK |
| indirect_recall-18 | indirect_recall | X | X | X | OK |
| indirect_recall-19 | indirect_recall | X | OK | X | OK |
| distractor_resistance-03 | distractor_resistance | OK | X | OK | OK |
| distractor_resistance-08 | distractor_resistance | OK | X | OK | OK |
| distractor_resistance-18 | distractor_resistance | OK | X | OK | OK |
| abstention-01 | abstention | X | X | OK | OK |
| abstention-02 | abstention | OK | X | OK | OK |
| abstention-03 | abstention | X | X | OK | OK |
| abstention-04 | abstention | X | OK | OK | OK |
| abstention-05 | abstention | X | OK | OK | OK |
| abstention-07 | abstention | X | OK | OK | OK |
| abstention-09 | abstention | OK | X | OK | OK |
| abstention-10 | abstention | OK | X | OK | OK |
| abstention-13 | abstention | OK | X | OK | OK |
| abstention-16 | abstention | OK | X | OK | OK |
| abstention-17 | abstention | OK | X | OK | OK |
| abstention-18 | abstention | OK | X | OK | OK |
| abstention-19 | abstention | X | X | OK | OK |

