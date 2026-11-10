# Relevance-first reader E2E - 20261111_002354

> **Paired experiment.** Same frozen reader, same questions, two product-path arms that differ only in current-pool allocation order. Questions: 200. `--limit 0`.

| field | value |
| --- | --- |
| code | `baa9f4a (dirty)` |
| reader | `qwen2.5:7b-instruct` |
| run | `controlled_20261111_002354` |
| questions | 200 |
| repeats | 1 |

## Headline

- accuracy: 41.5% -> 51.5% (diff 95% CI [+3.5%, +16.0%])
- discordant pairs: off-only=12, on-only=32, McNemar exact p=0.0037 (significant)

## Per category

| category | n | off | on | off-only | on-only | p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| abstention | 20 | 65.0% | 85.0% | 1 | 5 | 0.2188 |
| compression_recovery | 20 | 45.0% | 80.0% | 0 | 7 | 0.0156 |
| contradiction_handling | 20 | 0.0% | 0.0% | 0 | 0 | 1.0000 |
| distractor_resistance | 20 | 75.0% | 40.0% | 8 | 1 | 0.0391 |
| factual_recall | 20 | 90.0% | 100.0% | 0 | 2 | 0.4795 |
| indirect_recall | 20 | 0.0% | 30.0% | 0 | 6 | 0.0312 |
| knowledge_updates | 20 | 55.0% | 80.0% | 3 | 8 | 0.2266 |
| multi_session_recall | 20 | 85.0% | 100.0% | 0 | 3 | 0.2482 |
| reflection_reinterpretation | 20 | 0.0% | 0.0% | 0 | 0 | 1.0000 |
| temporal_reasoning | 20 | 0.0% | 0.0% | 0 | 0 | 1.0000 |

## Answer flips

| question | category | off | on |
| --- | --- | --- | --- |
| factual_recall-00 | factual_recall | X | OK |
| factual_recall-14 | factual_recall | X | OK |
| multi_session_recall-01 | multi_session_recall | X | OK |
| multi_session_recall-03 | multi_session_recall | X | OK |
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
| distractor_resistance-09 | distractor_resistance | OK | X |
| distractor_resistance-10 | distractor_resistance | OK | X |
| distractor_resistance-11 | distractor_resistance | OK | X |
| distractor_resistance-12 | distractor_resistance | OK | X |
| distractor_resistance-13 | distractor_resistance | OK | X |
| distractor_resistance-14 | distractor_resistance | OK | X |
| distractor_resistance-15 | distractor_resistance | OK | X |
| distractor_resistance-17 | distractor_resistance | OK | X |
| abstention-01 | abstention | X | OK |
| abstention-03 | abstention | X | OK |
| abstention-04 | abstention | X | OK |
| abstention-08 | abstention | X | OK |
| abstention-11 | abstention | OK | X |
| abstention-19 | abstention | X | OK |
| compression_recovery-00 | compression_recovery | X | OK |
| compression_recovery-01 | compression_recovery | X | OK |
| compression_recovery-03 | compression_recovery | X | OK |
| compression_recovery-05 | compression_recovery | X | OK |
| compression_recovery-08 | compression_recovery | X | OK |
| compression_recovery-09 | compression_recovery | X | OK |
| compression_recovery-13 | compression_recovery | X | OK |

