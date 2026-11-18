"""Unit tests for the M24 BEAM harness (no model, no real data).

The three properties that matter here are the ones M23 found broken in the old
adapter: the gold view must be unreachable from the reader, the prompt must be
category-free, and the scorer must be one rule for every category.  Everything
else is wiring.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
for extra in (REPO / "src", REPO / "scripts" / "benchmarks"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import beam_confirmatory as harness  # noqa: E402
import verify_eval_seal as seal  # noqa: E402


# ---------------------------------------------------------------- leak boundary


class TestQuestionView:
    def test_the_view_carries_exactly_five_fields(self) -> None:
        view = harness.QuestionView(
            qid="beam_100K_c2_abstention_0",
            scale="100K",
            conversation="2",
            category="abstention",
            question_text="q?",
        )
        assert set(vars(view)) == {
            "qid",
            "scale",
            "conversation",
            "category",
            "question_text",
        }

    def test_the_view_has_no_gold_attribute(self) -> None:
        view = harness.QuestionView(
            qid="beam_100K_c2_abstention_0",
            scale="100K",
            conversation="2",
            category="abstention",
            question_text="q?",
        )
        for gold_field in ("ideal", "rubric", "source_chat_ids", "ideal_response", "answer"):
            assert not hasattr(view, gold_field)

    def test_the_view_is_frozen(self) -> None:
        view = harness.QuestionView(
            qid="a", scale="100K", conversation="2", category="c", question_text="q"
        )
        with pytest.raises(Exception):
            view.question_text = "leak"  # type: ignore[misc]

    def test_an_extra_field_is_refused(self) -> None:
        with pytest.raises(TypeError):
            harness.QuestionView(  # type: ignore[call-arg]
                qid="a",
                scale="100K",
                conversation="2",
                category="c",
                question_text="q",
                rubric=("gold",),
            )


def _write(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _beam_repo(tmp_path: Path, conversations: tuple[str, ...] = ("1", "2")) -> Path:
    for conversation in conversations:
        _write(
            tmp_path
            / "datasets"
            / "official"
            / "beam"
            / "100K"
            / conversation
            / "probing_questions.json",
            {
                "abstention": [
                    {
                        "question": f"conv{conversation} q0?",
                        "ideal_response": "GOLD-ANSWER-ZERO",
                        "rubric": ["LLM response should state: GOLD-RUBRIC-ZERO"],
                        "source_chat_ids": [7],
                    },
                    {
                        "question": f"conv{conversation} q1?",
                        "ideal_response": "GOLD-ANSWER-ONE",
                        "rubric": ["GOLD-RUBRIC-ONE"],
                    },
                ]
            },
        )
    return tmp_path


class TestLoadViews:
    def test_views_carry_only_the_question_text(self, tmp_path: Path) -> None:
        repo = _beam_repo(tmp_path)
        ids = ["beam_100K_c2_abstention_0", "beam_100K_c2_abstention_1"]
        views = harness.load_views(repo, ids)
        assert [view.question_text for view in views] == ["conv2 q0?", "conv2 q1?"]
        for view in views:
            assert "GOLD" not in view.question_text
            assert set(vars(view)) == {
                "qid",
                "scale",
                "conversation",
                "category",
                "question_text",
            }

    def test_an_unsealed_id_is_refused(self, tmp_path: Path) -> None:
        repo = _beam_repo(tmp_path)
        with pytest.raises(SystemExit):
            harness.load_views(repo, ["beam_100K_c2_abstention_9"])

    def test_gold_is_loaded_separately(self, tmp_path: Path) -> None:
        repo = _beam_repo(tmp_path)
        ids = ["beam_100K_c2_abstention_0", "beam_100K_c2_abstention_1"]
        gold = harness.load_gold(repo, harness.load_views(repo, ids))
        assert gold["beam_100K_c2_abstention_0"].ideal == "GOLD-ANSWER-ZERO"
        assert gold["beam_100K_c2_abstention_0"].rubric == (
            "LLM response should state: GOLD-RUBRIC-ZERO",
        )
        assert gold["beam_100K_c2_abstention_1"].ideal == "GOLD-ANSWER-ONE"


class TestPromptIsGoldFree:
    def test_the_reader_prompt_holds_no_gold(self) -> None:
        # The reader's only inputs are the question text and the compiled
        # context; if either carried gold, this would see it.
        from artificial_memory.research.benchmarks.llm import OllamaAnswerer

        answerer = OllamaAnswerer()
        try:
            messages = answerer.build_answer_messages(
                "what did I name the service?", "[USER]: I called it aurora."
            )
        finally:
            answerer.close()
        blob = json.dumps(messages)
        assert "aurora" in blob  # the context does reach the prompt
        for forbidden in ("ideal_response", "rubric", "GOLD", "should state"):
            assert forbidden not in blob

    def test_no_per_category_instruction_survives(self) -> None:
        # M23 3.2: the old prompt hard-coded category names and dataset facts.
        source = (REPO / "scripts" / "benchmarks" / "beam_confirmatory.py").read_text(
            encoding="utf-8"
        )
        for literal in ("120ms", "March 29", "Socket.io", "MongoDB", "Jest", "ESLint"):
            assert literal not in source


# ---------------------------------------------------------------- scorer


class TestRubricPayload:
    def test_a_scoring_cue_is_stripped(self) -> None:
        assert harness.rubric_payload("LLM response should state: 2 days") == "2 days"

    def test_contain_and_mention_are_also_cues(self) -> None:
        assert harness.rubric_payload("The answer should contain: a cache") == "a cache"
        assert harness.rubric_payload("It should mention: which is correct?") == (
            "which is correct?"
        )

    def test_an_item_without_a_cue_is_kept_whole(self) -> None:
        assert harness.rubric_payload("Debounce implementation") == "Debounce implementation"


class TestContentTokens:
    def test_stopwords_are_dropped(self) -> None:
        assert harness.content_tokens("the answer is in the context") == [
            "answer",
            "context",
        ]

    def test_thousands_separators_are_folded(self) -> None:
        assert harness.content_tokens("1,200 calls per day") == ["1200", "calls", "day"]

    def test_punctuation_is_not_a_token(self) -> None:
        assert harness.content_tokens("clean-up: yes;") == ["clean", "up"]

    def test_numbers_survive_even_when_short(self) -> None:
        assert harness.content_tokens("2 days") == ["2", "days"]


class TestItemCoverage:
    def test_full_match_is_one(self) -> None:
        assert harness.item_coverage("vanilla JavaScript ES2021", ["vanilla", "javascript", "es2021"]) == 1.0

    def test_no_match_is_zero(self) -> None:
        assert harness.item_coverage("Redis pubsub", ["mongodb", "transactions"]) == 0.0

    def test_partial_match_is_the_fraction(self) -> None:
        value = harness.item_coverage("HTML5 CSS3 Sass", ["html5", "css3"])
        assert value == pytest.approx(2 / 3)

    def test_a_prefix_stem_matches(self) -> None:
        assert harness.item_coverage("deploy the service", ["deployment", "service"]) == 1.0

    def test_a_three_letter_prefix_does_not_match(self) -> None:
        # `cat` must not be credited by `category`.
        assert harness.item_coverage("cat", ["category"]) == 0.0

    def test_an_empty_payload_scores_zero(self) -> None:
        assert harness.item_coverage("should state: ", ["anything"]) == 0.0


class TestScoreAnswer:
    def _gold(self, *rubric: str) -> harness.Gold:
        return harness.Gold(qid="q", ideal="", rubric=rubric)

    def test_score_is_the_mean_over_items(self) -> None:
        gold = self._gold(
            "LLM response should state: four",
            "LLM response should state: cache and notes",
        )
        result = harness.score_answer(gold, "Four. Cache and notes.")
        assert result["score"] == 1.0
        assert result["passed"] is True

    def test_partial_credit_is_recorded_per_item(self) -> None:
        gold = self._gold("LLM response should state: cache and notes")
        result = harness.score_answer(gold, "cache")
        assert result["score"] == pytest.approx(0.5)
        assert result["passed"] is True
        assert result["items"][0]["payload"] == "cache and notes"

    def test_below_the_threshold_does_not_pass(self) -> None:
        gold = self._gold("LLM response should state: alpha beta gamma")
        result = harness.score_answer(gold, "alpha")
        assert result["score"] == pytest.approx(1 / 3)
        assert result["passed"] is False

    def test_an_empty_rubric_scores_zero_rather_than_crashing(self) -> None:
        assert harness.score_answer(self._gold(), "anything")["score"] == 0.0

    def test_the_prediction_is_never_rewritten(self) -> None:
        # M23 3.3: the old scorer replaced a non-abstaining output with the
        # canonical refusal.  Here the text in is the text scored.
        gold = self._gold("Based on the provided chat, there is no information related to it")
        result = harness.score_answer(gold, "I don't know.")
        assert result["score"] == 0.0

    def test_the_abstention_bias_is_explicit(self) -> None:
        # A correct one-word refusal earns little: the rubric payload is the
        # full canonical sentence.  Encoded so nobody "fixes" it silently.
        gold = self._gold(
            "Based on the provided chat, there is no information related to the "
            "specific ESLint rules enforced from the Airbnb style guide"
        )
        score = harness.score_answer(gold, "I don't know.")["score"]
        assert score == 0.0
        # Naming the topic does earn partial credit, but only for the tokens it
        # actually shares: the refusal frame itself is not a content match.
        assert harness.score_answer(gold, "No information about ESLint rules.")["score"] > 0.2


# ---------------------------------------------------------------- statistics


class TestMcNemarExact:
    def test_no_discordant_pairs_is_p_one(self) -> None:
        assert harness.mcnemar_exact(0, 0) == 1.0

    def test_a_balanced_split_is_p_one(self) -> None:
        assert harness.mcnemar_exact(5, 5) == 1.0

    def test_it_is_symmetric(self) -> None:
        assert harness.mcnemar_exact(3, 9) == harness.mcnemar_exact(9, 3)

    def test_an_extreme_split_is_significant(self) -> None:
        assert harness.mcnemar_exact(0, 10) < 0.01

    def test_it_matches_scipy(self) -> None:
        from scipy.stats import binomtest

        for b, c in ((3, 9), (10, 22), (0, 7), (18, 31)):
            expected = binomtest(min(b, c), b + c, 0.5).pvalue
            assert harness.mcnemar_exact(b, c) == pytest.approx(min(1.0, expected))


class TestPairedT:
    def test_identical_deltas_are_p_one(self) -> None:
        assert harness.paired_t([0.0, 0.0, 0.0])["p"] == 1.0

    def test_a_consistent_gain_is_detectable(self) -> None:
        result = harness.paired_t([0.2] * 30)
        assert result["n"] == 30
        assert result["mean"] == pytest.approx(0.2)

    def test_a_single_value_has_no_test(self) -> None:
        assert harness.paired_t([0.5])["p"] == 1.0


class TestBootstrapCi:
    def test_it_is_deterministic_for_a_seed(self) -> None:
        deltas = [0.0, 0.1, -0.05, 0.2, 0.0, 0.15]
        assert harness.bootstrap_ci(deltas) == harness.bootstrap_ci(deltas)

    def test_it_brackets_the_mean(self) -> None:
        deltas = [0.0, 0.1, -0.05, 0.2, 0.0, 0.15]
        ci = harness.bootstrap_ci(deltas)
        mean = sum(deltas) / len(deltas)
        assert ci["low"] <= mean <= ci["high"]

    def test_all_zero_deltas_collapse(self) -> None:
        assert harness.bootstrap_ci([0.0] * 50) == {"low": 0.0, "high": 0.0}

    def test_an_empty_input_is_zero(self) -> None:
        assert harness.bootstrap_ci([]) == {"low": 0.0, "high": 0.0}


class TestDecide:
    def test_a_floor_blocks_any_claim(self) -> None:
        assert harness.decide(0.5, {"low": 0.4, "high": 0.6}, "UNDERPOWERED_FLOOR") == (
            "NO_CLAIM_FLOOR"
        )

    def test_a_ceiling_blocks_any_claim(self) -> None:
        assert harness.decide(0.1, {"low": 0.05, "high": 0.15}, "UNDERPOWERED_CEILING") == (
            "NO_CLAIM_CEILING"
        )

    def test_a_material_gain_ships(self) -> None:
        assert harness.decide(0.05, {"low": 0.01, "high": 0.09}, "TESTED") == "SHIP"

    def test_a_material_loss_is_a_regression(self) -> None:
        assert harness.decide(-0.05, {"low": -0.09, "high": -0.01}, "TESTED") == "REGRESSION"

    def test_a_detectable_small_move_is_not_shipped(self) -> None:
        assert harness.decide(0.004, {"low": 0.001, "high": 0.007}, "TESTED") == (
            "DETECTABLE_BUT_IMMATERIAL"
        )

    def test_a_straddling_interval_is_null(self) -> None:
        assert harness.decide(0.06, {"low": -0.02, "high": 0.14}, "TESTED") == "NULL"


class TestSummarise:
    def _record(self, category: str, control: float, treatment: float) -> dict:
        return {
            "question_id": f"beam_100K_c2_{category}_0",
            "category": category,
            "scores": {
                "control": {"score": control, "passed": control >= 0.5},
                "treatment": {"score": treatment, "passed": treatment >= 0.5},
            },
            "context_sha256": {"control": "a", "treatment": "b"},
        }

    def test_the_means_and_delta_are_paired(self) -> None:
        summary = harness.summarise(
            [self._record("abstention", 0.2, 0.4), self._record("temporal_reasoning", 0.6, 0.6)]
        )
        assert summary["n"] == 2
        assert summary["mean"]["control"] == pytest.approx(0.4)
        assert summary["mean"]["treatment"] == pytest.approx(0.5)
        assert summary["delta"] == pytest.approx(0.1)
        assert summary["context_changed_fraction"] == 1.0

    def test_mcnemar_counts_the_discordant_pairs(self) -> None:
        summary = harness.summarise(
            [
                self._record("a", 0.1, 0.9),
                self._record("b", 0.9, 0.1),
                self._record("c", 0.9, 0.9),
                self._record("d", 0.1, 0.1),
            ]
        )
        mcnemar = summary["mcnemar"]
        assert (mcnemar["control_only"], mcnemar["treatment_only"]) == (1, 1)
        assert (mcnemar["both_pass"], mcnemar["neither_pass"]) == (1, 1)

    def test_a_floored_control_arm_makes_no_claim(self) -> None:
        summary = harness.summarise([self._record("a", 0.01, 0.08)])
        assert summary["endpoint_status"] == "UNDERPOWERED_FLOOR"
        assert summary["decision"] == "NO_CLAIM_FLOOR"

    def test_per_category_means_are_reported(self) -> None:
        summary = harness.summarise(
            [self._record("a", 0.2, 0.3), self._record("a", 0.4, 0.3), self._record("b", 0.5, 0.5)]
        )
        assert summary["by_category"]["a"] == {"n": 2, "control": 0.3, "treatment": 0.3}
        assert summary["by_category"]["b"]["n"] == 1


# ---------------------------------------------------------------- slice + gate


class TestBeamSliceIds:
    def _meta(self) -> dict[str, dict]:
        meta = {}
        for scale in ("100K", "500K"):
            for conversation in ("1", "2", "3"):
                meta[f"beam_{scale}_c{conversation}_abstention_0"] = {
                    "scale": scale,
                    "conversation": conversation,
                    "category": "abstention",
                    "index": 0,
                    "question": "q",
                }
        return meta

    def test_it_keeps_100k_conversations_2_to_20(self) -> None:
        ids = harness.beam_slice_ids(self._meta())
        assert ids == ["beam_100K_c2_abstention_0", "beam_100K_c3_abstention_0"]

    def test_it_drops_the_scored_conversation(self) -> None:
        assert "beam_100K_c1_abstention_0" not in harness.beam_slice_ids(self._meta())


class TestLimitPerCategory:
    def test_it_keeps_the_first_n_of_each_category(self) -> None:
        meta = {
            "a0": {"category": "a"},
            "a1": {"category": "a"},
            "a2": {"category": "a"},
            "b0": {"category": "b"},
        }
        assert harness.limit_per_category(["a0", "a1", "a2", "b0"], 1, meta) == ["a0", "b0"]

    def test_zero_means_no_limit(self) -> None:
        meta = {"a0": {"category": "a"}, "a1": {"category": "a"}}
        assert harness.limit_per_category(["a0", "a1"], 0, meta) == ["a0", "a1"]


class TestGate:
    def _seal(self, tmp_path: Path, verdict: str) -> Path:
        path = tmp_path / "eval_seal.json"
        path.write_text(
            json.dumps(
                {
                    "milestone": "M23",
                    "splits": {
                        harness.SPLIT_NAME: {
                            "n": 380,
                            "ids_sha256": "x",
                            "dataset_sha256": "y",
                            "verdict": verdict,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        return path

    def test_a_clean_split_passes(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(seal, "check", lambda root: [])
        monkeypatch.setattr(seal, "SEAL_PATH", self._seal(tmp_path, "clean"))
        info = harness.gate(tmp_path)
        assert info["verdict_at_start"] == "clean"

    def test_drift_refuses_the_run(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(seal, "check", lambda root: ["ids_sha256 changed"])
        monkeypatch.setattr(seal, "SEAL_PATH", self._seal(tmp_path, "clean"))
        with pytest.raises(SystemExit):
            harness.gate(tmp_path)

    def test_a_spent_split_refuses_the_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(seal, "check", lambda root: [])
        monkeypatch.setattr(seal, "SEAL_PATH", self._seal(tmp_path, "spent"))
        with pytest.raises(SystemExit):
            harness.gate(tmp_path)
        assert harness.gate(tmp_path, allow_spent=True)["verdict_at_start"] == "spent"

    def test_an_unknown_split_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(seal, "check", lambda root: [])
        monkeypatch.setattr(seal, "SEAL_PATH", self._seal(tmp_path, "clean"))
        with pytest.raises(SystemExit):
            harness.gate(tmp_path, split="not_a_split")


# ---------------------------------------------------------------- conversation I/O


class TestLoadChat:
    def test_a_flat_layout_is_flattened(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path / "chat.json",
            [
                {
                    "turns": [
                        [
                            {"role": "user", "content": "hello", "id": 1},
                            {"role": "assistant", "content": "hi", "id": 2},
                        ]
                    ]
                }
            ],
        )
        turns = harness.load_chat(path)
        assert [turn["content"] for turn in turns] == ["hello", "hi"]
        assert [turn["turn_id"] for turn in turns] == [1, 2]
        assert turns[0]["role"] == "user"

    def test_the_nested_10m_layout_is_flattened(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path / "chat.json",
            [
                {
                    "plan-1": [
                        {"turns": [[{"role": "user", "content": "a", "id": 1}]]},
                        {"turns": [[{"role": "assistant", "content": "b", "id": 2}]]},
                    ]
                }
            ],
        )
        assert [turn["content"] for turn in harness.load_chat(path)] == ["a", "b"]

    def test_blank_turns_are_skipped(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path / "chat.json",
            [{"turns": [[{"role": "user", "content": "  ", "id": 1}]]}],
        )
        assert harness.load_chat(path) == []


class TestIngestTurns:
    def test_each_turn_becomes_one_record(self) -> None:
        records = harness.ingest_turns(
            [{"turn_id": 1, "msg_id": 5, "role": "user", "content": "hello"}]
        )
        assert len(records) == 1
        assert records[0].metadata["msg_id"] == 5
        assert records[0].entity == "USER"
        assert records[0].value == "hello"

    def test_a_long_message_is_split(self) -> None:
        body = "\n".join(f"line {index} " + "x" * 100 for index in range(40))
        records = harness.ingest_turns(
            [{"turn_id": 1, "msg_id": 5, "role": "assistant", "content": body}]
        )
        assert len(records) > 1
        assert [record.metadata["part"] for record in records] == list(range(len(records)))


# ---------------------------------------------------------------- real data (optional)


@pytest.mark.skipif(
    not (REPO / "datasets" / "official" / "beam" / "100K" / "2" / "probing_questions.json").is_file(),
    reason="BEAM 100K is not present in this checkout",
)
class TestSealedSliceIsUsable:
    def test_every_sealed_question_has_a_view_and_gold(self) -> None:
        entry = json.loads(
            (REPO / "benchmark_config" / "eval_seal.json").read_text(encoding="utf-8")
        )["splits"][harness.SPLIT_NAME]
        meta = seal.load_beam(REPO)
        ids = harness.beam_slice_ids(meta)
        assert len(ids) == entry["n"]
        assert seal.sha256_of_ids(ids) == entry["ids_sha256"]
        views = harness.load_views(REPO, ids)
        gold = harness.load_gold(REPO, views)
        assert len(views) == len(gold) == entry["n"]
        for view in views:
            assert view.conversation != "1"
            assert view.scale == "100K"
            # Some categories (instruction/preference compliance) carry no
            # reference answer at all; every question does carry a rubric.
            assert isinstance(gold[view.qid].ideal, str)
            assert gold[view.qid].rubric, view.qid

    def test_the_rubric_covers_every_question(self) -> None:
        meta = seal.load_beam(REPO)
        views = harness.load_views(REPO, harness.beam_slice_ids(meta))
        gold = harness.load_gold(REPO, views)
        items = sum(len(gold[view.qid].rubric) for view in views)
        assert items > len(views)  # more than one criterion per question on average


class TestGoldCannotReachTheReader:
    def test_load_views_never_reads_a_gold_key(self, tmp_path: Path) -> None:
        # A meta entry that raises on any gold key: if the view builder touched
        # one, this test would fail instead of the leak shipping.
        gold_keys = {
            "ideal",
            "ideal_response",
            "ideal_answer",
            "ideal_summary",
            "answer",
            "rubric",
            "source_chat_ids",
            "compliance_indicators",
        }

        class Trap(dict):
            def __getitem__(self, key: str) -> object:
                if key in gold_keys:
                    raise AssertionError(f"the view builder read gold: {key}")
                return super().__getitem__(key)

            def get(self, key: str, default: object = None) -> object:
                if key in gold_keys:
                    raise AssertionError(f"the view builder read gold: {key}")
                return super().get(key, default)

        meta = {
            "beam_100K_c2_abstention_0": Trap(
                scale="100K",
                conversation="2",
                category="abstention",
                index=0,
                question="q?",
            )
        }
        import beam_confirmatory as module

        original = module.seal.load_beam
        module.seal.load_beam = lambda root: meta  # type: ignore[assignment]
        try:
            views = module.load_views(tmp_path, ["beam_100K_c2_abstention_0"])
        finally:
            module.seal.load_beam = original  # type: ignore[assignment]
        assert views[0].question_text == "q?"

    def test_gold_is_only_read_by_the_scorer(self) -> None:
        source = (REPO / "scripts" / "benchmarks" / "beam_confirmatory.py").read_text(
            encoding="utf-8"
        )
        run_body = source.split("def run(", 1)[1]
        # Exactly one gold lookup in the run loop, and it is the scoring call.
        assert run_body.count("gold[") == 1
        assert "score_answer(gold[view.qid]" in run_body
        # The reader is called with the view's question text and the context
        # only -- there is no third argument through which gold could ride.
        assert "answerer.answer(view.question_text, contexts[arm])" in run_body


class TestHarnessHasNoCategoryBranch:
    def test_the_scorer_does_not_name_any_category(self) -> None:
        source = (REPO / "scripts" / "benchmarks" / "beam_confirmatory.py").read_text(
            encoding="utf-8"
        )
        scorer = source.split("def score_answer", 1)[1].split("def mcnemar_exact", 1)[0]
        for category in (
            "abstention",
            "contradiction",
            "event_ordering",
            "knowledge_update",
            "multi_session",
            "summarization",
            "temporal",
            "preference",
            "instruction",
        ):
            assert category not in scorer

    def test_mcnemar_is_exact_not_asymptotic(self) -> None:
        # A normal approximation would return ~0.045 here; the exact test is
        # the difference between a claim and a guess at this n.
        assert harness.mcnemar_exact(1, 9) == pytest.approx(0.021484375)
        assert not math.isclose(harness.mcnemar_exact(1, 9), 0.0455, abs_tol=0.01)
