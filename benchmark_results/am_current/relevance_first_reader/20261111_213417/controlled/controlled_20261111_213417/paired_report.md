# Relevance-first reader E2E - 20261111_213417

> **Paired experiment.** Same frozen reader, same questions, product-path arms that differ only in current-pool allocation order. Questions: 200. `--limit 0`.

| field | value |
| --- | --- |
| code | `6dc8b39 (dirty)` |
| reader | `qwen2.5:7b-instruct` |
| run | `controlled_20261111_213417` |
| questions | 200 |
| repeats | 1 |

## Headline

- accuracy (relevance vs off): 43.0% -> 49.5% (diff 95% CI [-0.5%, +13.5%])
- discordant pairs: off-only=18, on-only=31, McNemar exact p=0.0854 (not significant)

## Per category

| category | n | off | on | off-only | on-only | p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| abstention | 20 | 90.0% | 45.0% | 9 | 0 | 0.0039 |
| compression_recovery | 20 | 45.0% | 75.0% | 0 | 6 | 0.0312 |
| contradiction_handling | 20 | 0.0% | 0.0% | 0 | 0 | 1.0000 |
| distractor_resistance | 20 | 70.0% | 65.0% | 6 | 5 | 1.0000 |
| factual_recall | 20 | 90.0% | 100.0% | 0 | 2 | 0.4795 |
| indirect_recall | 20 | 0.0% | 30.0% | 0 | 6 | 0.0312 |
| knowledge_updates | 20 | 55.0% | 80.0% | 3 | 8 | 0.2266 |
| multi_session_recall | 20 | 80.0% | 100.0% | 0 | 4 | 0.1250 |
| reflection_reinterpretation | 20 | 0.0% | 0.0% | 0 | 0 | 1.0000 |
| temporal_reasoning | 20 | 0.0% | 0.0% | 0 | 0 | 1.0000 |

## Answer flips

| question | category | off | on |
| --- | --- | --- | --- |
| factual_recall-00 | factual_recall | X | OK |
| factual_recall-14 | factual_recall | X | OK |
| multi_session_recall-01 | multi_session_recall | X | OK |
| multi_session_recall-03 | multi_session_recall | X | OK |
| multi_session_recall-04 | multi_session_recall | X | OK |
| multi_session_recall-16 | multi_session_recall | X | OK |
| knowledge_updates-00 | knowledge_updates | X | OK |
| knowledge_updates-01 | knowledge_updates | X | OK |
| knowledge_updates-03 | knowledge_updates | X | OK |
| knowledge_updates-04 | knowledge_updates | X | OK |
| knowledge_updates-05 | knowledge_updates | X | OK |
| knowledge_updates-06 | knowledge_updates | X | OK |
| knowledge_updates-09 | knowledge_updates | X | OK |
| knowledge_updates-11 | knowledge_updates | X | OK |
| knowledge_updates-13 | knowledge_updates | OK | X |
| knowledge_updates-14 | knowledge_updates | OK | X |
| knowledge_updates-17 | knowledge_updates | OK | X |
| indirect_recall-01 | indirect_recall | X | OK |
| indirect_recall-02 | indirect_recall | X | OK |
| indirect_recall-03 | indirect_recall | X | OK |
| indirect_recall-05 | indirect_recall | X | OK |
| indirect_recall-16 | indirect_recall | X | OK |
| indirect_recall-18 | indirect_recall | X | OK |
| distractor_resistance-00 | distractor_resistance | X | OK |
| distractor_resistance-03 | distractor_resistance | OK | X |
| distractor_resistance-05 | distractor_resistance | X | OK |
| distractor_resistance-06 | distractor_resistance | X | OK |
| distractor_resistance-07 | distractor_resistance | OK | X |
| distractor_resistance-09 | distractor_resistance | X | OK |
| distractor_resistance-10 | distractor_resistance | OK | X |
| distractor_resistance-11 | distractor_resistance | X | OK |
| distractor_resistance-15 | distractor_resistance | OK | X |
| distractor_resistance-17 | distractor_resistance | OK | X |
| distractor_resistance-19 | distractor_resistance | OK | X |
| abstention-06 | abstention | OK | X |
| abstention-07 | abstention | OK | X |
| abstention-09 | abstention | OK | X |
| abstention-10 | abstention | OK | X |
| abstention-11 | abstention | OK | X |
| abstention-12 | abstention | OK | X |
| abstention-16 | abstention | OK | X |
| abstention-17 | abstention | OK | X |
| abstention-18 | abstention | OK | X |
| compression_recovery-01 | compression_recovery | X | OK |
| compression_recovery-03 | compression_recovery | X | OK |
| compression_recovery-05 | compression_recovery | X | OK |
| compression_recovery-08 | compression_recovery | X | OK |
| compression_recovery-09 | compression_recovery | X | OK |
| compression_recovery-13 | compression_recovery | X | OK |

