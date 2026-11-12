# Relevance-first reader E2E - 20261111_222256

> **Paired experiment.** Same frozen reader, same questions, product-path arms that differ only in current-pool allocation order. Questions: 200. `--limit 0`.

| field | value |
| --- | --- |
| code | `a9f00f5 (dirty)` |
| reader | `qwen2.5:7b-instruct` |
| run | `controlled_20261111_222256` |
| questions | 200 |
| repeats | 1 |

## Headline

- accuracy (relevance vs off): 43.0% -> 49.0% (diff 95% CI [-0.5%, +13.0%])
- discordant pairs: off-only=19, on-only=31, McNemar exact p=0.1189 (not significant)
- accuracy (bound vs off): 43.0% -> 60.0% (diff 95% CI [+12.0%, +22.5%])
- discordant pairs: off-only=1, bound-only=35, McNemar exact p=0.0000 (significant)

## Per category

| category | n | off | on | bound | on-only vs off | bound-only vs off | p (off vs bound) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstention | 20 | 90.0% | 40.0% | 95.0% | 1 | 2 | 1.0000 |
| compression_recovery | 20 | 45.0% | 75.0% | 100.0% | 0 | 11 | 0.0010 |
| contradiction_handling | 20 | 0.0% | 0.0% | 0.0% | 0 | 0 | 1.0000 |
| distractor_resistance | 20 | 70.0% | 65.0% | 100.0% | 0 | 6 | 0.0312 |
| factual_recall | 20 | 90.0% | 100.0% | 100.0% | 0 | 2 | 0.4795 |
| indirect_recall | 20 | 0.0% | 30.0% | 5.0% | 0 | 1 | 1.0000 |
| knowledge_updates | 20 | 55.0% | 80.0% | 100.0% | 0 | 9 | 0.0039 |
| multi_session_recall | 20 | 80.0% | 100.0% | 100.0% | 0 | 4 | 0.1250 |
| reflection_reinterpretation | 20 | 0.0% | 0.0% | 0.0% | 0 | 0 | 1.0000 |
| temporal_reasoning | 20 | 0.0% | 0.0% | 0.0% | 0 | 0 | 1.0000 |

## Answer flips

| question | category | off | on | bound |
| --- | --- | --- | --- | --- |
| factual_recall-00 | factual_recall | X | OK | OK |
| factual_recall-14 | factual_recall | X | OK | OK |
| multi_session_recall-01 | multi_session_recall | X | OK | OK |
| multi_session_recall-03 | multi_session_recall | X | OK | OK |
| multi_session_recall-04 | multi_session_recall | X | OK | OK |
| multi_session_recall-16 | multi_session_recall | X | OK | OK |
| knowledge_updates-00 | knowledge_updates | X | OK | OK |
| knowledge_updates-01 | knowledge_updates | X | OK | OK |
| knowledge_updates-03 | knowledge_updates | X | OK | OK |
| knowledge_updates-04 | knowledge_updates | X | OK | OK |
| knowledge_updates-05 | knowledge_updates | X | OK | OK |
| knowledge_updates-06 | knowledge_updates | X | OK | OK |
| knowledge_updates-08 | knowledge_updates | X | X | OK |
| knowledge_updates-09 | knowledge_updates | X | OK | OK |
| knowledge_updates-11 | knowledge_updates | X | OK | OK |
| knowledge_updates-13 | knowledge_updates | OK | X | OK |
| knowledge_updates-14 | knowledge_updates | OK | X | OK |
| knowledge_updates-17 | knowledge_updates | OK | X | OK |
| indirect_recall-01 | indirect_recall | X | OK | X |
| indirect_recall-02 | indirect_recall | X | OK | X |
| indirect_recall-03 | indirect_recall | X | OK | OK |
| indirect_recall-05 | indirect_recall | X | OK | X |
| indirect_recall-16 | indirect_recall | X | OK | X |
| indirect_recall-18 | indirect_recall | X | OK | X |
| distractor_resistance-00 | distractor_resistance | X | OK | OK |
| distractor_resistance-03 | distractor_resistance | OK | X | OK |
| distractor_resistance-05 | distractor_resistance | X | OK | OK |
| distractor_resistance-06 | distractor_resistance | X | OK | OK |
| distractor_resistance-07 | distractor_resistance | OK | X | OK |
| distractor_resistance-08 | distractor_resistance | X | X | OK |
| distractor_resistance-09 | distractor_resistance | X | OK | OK |
| distractor_resistance-10 | distractor_resistance | OK | X | OK |
| distractor_resistance-11 | distractor_resistance | X | OK | OK |
| distractor_resistance-15 | distractor_resistance | OK | X | OK |
| distractor_resistance-17 | distractor_resistance | OK | X | OK |
| distractor_resistance-19 | distractor_resistance | OK | X | OK |
| abstention-01 | abstention | X | X | OK |
| abstention-02 | abstention | X | X | OK |
| abstention-06 | abstention | OK | X | OK |
| abstention-07 | abstention | OK | X | X |
| abstention-09 | abstention | OK | X | OK |
| abstention-10 | abstention | OK | X | OK |
| abstention-11 | abstention | OK | X | OK |
| abstention-12 | abstention | OK | X | OK |
| abstention-16 | abstention | OK | X | OK |
| abstention-17 | abstention | OK | X | OK |
| abstention-18 | abstention | OK | X | OK |
| abstention-19 | abstention | OK | X | OK |
| compression_recovery-00 | compression_recovery | X | OK | OK |
| compression_recovery-01 | compression_recovery | X | OK | OK |
| compression_recovery-02 | compression_recovery | X | X | OK |
| compression_recovery-03 | compression_recovery | X | X | OK |
| compression_recovery-04 | compression_recovery | X | X | OK |
| compression_recovery-05 | compression_recovery | X | OK | OK |
| compression_recovery-07 | compression_recovery | X | X | OK |
| compression_recovery-08 | compression_recovery | X | OK | OK |
| compression_recovery-09 | compression_recovery | X | OK | OK |
| compression_recovery-13 | compression_recovery | X | OK | OK |
| compression_recovery-15 | compression_recovery | X | X | OK |

