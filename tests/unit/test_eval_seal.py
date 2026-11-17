"""Unit tests for the M22 split auditor and seal (no model, no real data).

Every test builds its own tiny dataset/split/result tree under ``tmp_path``, so
nothing here depends on (or touches) the real LoCoMo or LongMemEval files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "scripts" / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts" / "benchmarks"))

import verify_eval_seal as seal  # noqa: E402


# ---------------------------------------------------------------- ids


class TestCanonicalIds:
    def test_sorts_and_deduplicates(self) -> None:
        assert seal.canonical_ids(["b", "a", "b"]) == ["a", "b"]

    def test_hash_ignores_input_order(self) -> None:
        assert seal.sha256_of_ids(["a", "b"]) == seal.sha256_of_ids(["b", "a"])

    def test_hash_ignores_duplicates(self) -> None:
        assert seal.sha256_of_ids(["a", "a"]) == seal.sha256_of_ids(["a"])

    def test_hash_changes_when_one_id_changes(self) -> None:
        assert seal.sha256_of_ids(["a", "b"]) != seal.sha256_of_ids(["a", "c"])

    def test_hash_of_empty_set_is_stable(self) -> None:
        assert seal.sha256_of_ids([]) == seal.sha256_of_ids([])


class TestSha256OfFile:
    def test_matches_known_digest(self, tmp_path: Path) -> None:
        path = tmp_path / "x.txt"
        path.write_bytes(b"abc")
        # Known vector for SHA-256("abc").
        assert seal.sha256_of_file(path).startswith("ba7816bf8f01cfea")

    def test_one_byte_change_changes_the_digest(self, tmp_path: Path) -> None:
        first = tmp_path / "a.txt"
        second = tmp_path / "b.txt"
        first.write_bytes(b"abc")
        second.write_bytes(b"abd")
        assert seal.sha256_of_file(first) != seal.sha256_of_file(second)


class TestNormaliseId:
    def test_split_scheme_passes_through(self) -> None:
        assert seal.normalise_id("lc_conv-26_100") == "lc_conv-26_100"

    def test_run_scheme_is_mapped_to_split_scheme(self) -> None:
        assert seal.normalise_id("conv-26-qa-100") == "lc_conv-26_100"

    def test_surrounding_space_is_ignored(self) -> None:
        assert seal.normalise_id("  lc_conv-48_7 ") == "lc_conv-48_7"

    def test_unrelated_ids_are_rejected(self) -> None:
        for raw in ("", "9bbe84a2", "conv-26-qa-x", "lc_conv26_1", "conv-26-qa-1-2"):
            assert seal.normalise_id(raw) is None


# ---------------------------------------------------------------- datasets


class TestResolveLocomo:
    def test_returns_the_indexed_question(self, tmp_path: Path) -> None:
        data = {"conv-26": [{"question": "q0"}, {"question": "q1"}]}
        assert seal.resolve_locomo("lc_conv-26_1", data) == {"question": "q1"}

    def test_out_of_range_is_none(self) -> None:
        data = {"conv-26": [{"question": "q0"}]}
        assert seal.resolve_locomo("lc_conv-26_1", data) is None

    def test_unknown_conversation_is_none(self) -> None:
        assert seal.resolve_locomo("lc_conv-99_0", {"conv-26": []}) is None

    def test_unparsable_id_is_none(self) -> None:
        assert seal.resolve_locomo("9bbe84a2", {"conv-26": []}) is None

    def test_negative_index_is_none(self) -> None:
        data = {"conv-26": [{"question": "q0"}]}
        assert seal.resolve_locomo("lc_conv-26_-1", data) is None


class TestLocomoIdsFor:
    def test_filters_by_category(self) -> None:
        data = {
            "conv-42": [
                {"category": 1},
                {"category": 4},
                {"category": 5},
            ]
        }
        assert seal.locomo_ids_for(data, ["conv-42"], [1, 2, 3, 4]) == [
            "lc_conv-42_0",
            "lc_conv-42_1",
        ]

    def test_filters_by_conversation(self) -> None:
        data = {"conv-42": [{"category": 1}], "conv-48": [{"category": 1}]}
        assert seal.locomo_ids_for(data, ["conv-48"], [1]) == ["lc_conv-48_0"]

    def test_result_is_sorted(self) -> None:
        data = {"conv-9": [{"category": 1}, {"category": 1}]}
        assert seal.locomo_ids_for(data, ["conv-9"], [1]) == [
            "lc_conv-9_0",
            "lc_conv-9_1",
        ]


# ---------------------------------------------------------------- scanning


def _write(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class TestScanFile:
    def test_scored_record_is_both_referenced_and_scored(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path / "run.json",
            {"results": [{"question_id": "lc_conv-26_1", "predicted_answer": "x"}]},
        )
        reference = seal.scan_file(path, {"lc_conv-26_1"})
        assert reference is not None
        assert reference.referenced == {"lc_conv-26_1"}
        assert reference.scored == {"lc_conv-26_1"}

    def test_unscored_mention_is_referenced_only(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path / "audit.json",
            {"rows": [{"question_id": "lc_conv-26_1", "note": "seen"}]},
        )
        reference = seal.scan_file(path, {"lc_conv-26_1"})
        assert reference is not None
        assert reference.referenced == {"lc_conv-26_1"}
        assert reference.scored == set()

    def test_run_side_ids_are_normalised(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path / "old.json",
            {"results": [{"question_id": "conv-26-qa-1", "is_correct": True}]},
        )
        reference = seal.scan_file(path, {"lc_conv-26_1"})
        assert reference is not None
        assert reference.scored == {"lc_conv-26_1"}

    def test_file_without_the_id_is_not_reported(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "other.json", {"results": [{"question_id": "lc_conv-30_1"}]})
        assert seal.scan_file(path, {"lc_conv-26_1"}) is None

    def test_unparsable_json_is_referenced_but_never_scored(self, tmp_path: Path) -> None:
        path = tmp_path / "broken.json"
        path.write_text('{"results": [{"question_id": "lc_conv-26_1"}', encoding="utf-8")
        reference = seal.scan_file(path, {"lc_conv-26_1"})
        assert reference is not None
        assert reference.referenced == {"lc_conv-26_1"}
        assert reference.scored == set()

    def test_stamp_falls_back_to_the_filename(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path / "locomo_full_20261010_115839.json",
            {"results": [{"question_id": "lc_conv-26_1", "is_correct": False}]},
        )
        reference = seal.scan_file(path, {"lc_conv-26_1"})
        assert reference is not None
        assert reference.stamp == "20261010_115839"

    def test_run_stamp_field_wins(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path / "run_20260101_000000.json",
            {"run_stamp": "20260202_030405", "results": [{"question_id": "lc_conv-26_1"}]},
        )
        reference = seal.scan_file(path, {"lc_conv-26_1"})
        assert reference is not None
        assert reference.stamp == "20260202_030405"


class TestScanResults:
    def test_skipped_files_are_ignored(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "split.json", ["lc_conv-26_1"])
        _write(tmp_path / "run.json", {"results": [{"question_id": "lc_conv-26_1"}]})
        found = seal.scan_results(tmp_path, {"lc_conv-26_1"}, skip=[path])
        assert [Path(item.path).name for item in found] == ["run.json"]

    def test_non_json_files_are_ignored(self, tmp_path: Path) -> None:
        (tmp_path / "notes.txt").write_text("lc_conv-26_1", encoding="utf-8")
        assert seal.scan_results(tmp_path, {"lc_conv-26_1"}) == []


class TestRestrict:
    def test_narrows_to_the_requested_ids(self) -> None:
        original = [
            seal.Reference(
                path="a.json",
                referenced={"lc_conv-26_1", "lc_conv-30_1"},
                scored={"lc_conv-30_1"},
                stamp="20261010_115839",
            )
        ]
        narrowed = seal.restrict(original, {"lc_conv-30_1"})
        assert len(narrowed) == 1
        assert narrowed[0].referenced == {"lc_conv-30_1"}
        assert narrowed[0].scored == {"lc_conv-30_1"}
        assert narrowed[0].stamp == "20261010_115839"

    def test_files_with_no_shared_id_are_dropped(self) -> None:
        original = [seal.Reference(path="a.json", referenced={"lc_conv-26_1"})]
        assert seal.restrict(original, {"lc_conv-48_1"}) == []


# ---------------------------------------------------------------- verdicts


class TestVerdict:
    def test_no_references_is_clean(self) -> None:
        assert seal.verdict([], 10) == "clean"

    def test_referenced_only(self) -> None:
        assert seal.verdict([seal.Reference(path="a", referenced={"x"})], 10) == "referenced"

    def test_one_scored_id_makes_the_split_spent(self) -> None:
        references = [
            seal.Reference(path="a", referenced={"x"}),
            seal.Reference(path="b", referenced={"y"}, scored={"y"}),
        ]
        assert seal.verdict(references, 10) == "spent"


class TestSummarise:
    def test_counts_and_coverage(self) -> None:
        references = [
            seal.Reference(path="a", referenced={"x", "y"}, scored={"x"}, stamp="20260101_000000"),
            seal.Reference(path="b", referenced={"y"}, scored={"y"}, stamp="20260102_000000"),
        ]
        summary = seal.summarise(references, 4)
        assert summary["verdict"] == "spent"
        assert summary["files_referencing"] == 2
        assert summary["qids_referenced"] == 2
        assert summary["qids_scored"] == 2
        assert summary["coverage"] == 0.5

    def test_earliest_scored_uses_the_run_stamp(self) -> None:
        references = [
            seal.Reference(path="late", referenced={"x"}, scored={"x"}, stamp="20260102_000000"),
            seal.Reference(path="early", referenced={"x"}, scored={"x"}, stamp="20260101_000000"),
        ]
        summary = seal.summarise(references, 1)
        assert summary["earliest_scored_stamp"] == "20260101_000000"
        assert summary["earliest_scored_artifact"] == "early"

    def test_undated_files_are_counted_but_never_called_earliest(self) -> None:
        references = [
            seal.Reference(path="undated", referenced={"x"}, scored={"x"}),
            seal.Reference(path="dated", referenced={"x"}, scored={"x"}, stamp="20260101_000000"),
        ]
        summary = seal.summarise(references, 1)
        assert summary["files_scoring_undated"] == 1
        assert summary["earliest_scored_artifact"] == "dated"

    def test_empty_scan_is_clean(self) -> None:
        summary = seal.summarise([], 3)
        assert summary["verdict"] == "clean"
        assert summary["coverage"] == 0.0


# ---------------------------------------------------------------- power


class TestMcNemarNRequired:
    def test_reference_case(self) -> None:
        # z.975=1.959964, z.8=0.841621 -> 156.98 -> 157
        assert seal.mcnemar_n_required(0.15, 0.05) == 157

    def test_smaller_effect_needs_more_questions(self) -> None:
        assert seal.mcnemar_n_required(0.10, 0.05) > seal.mcnemar_n_required(0.15, 0.05)

    def test_more_discordance_at_the_same_net_effect_needs_more_questions(self) -> None:
        # Same net gain (+10pp), but a higher flip rate costs sample size.
        assert seal.mcnemar_n_required(0.30, 0.20) > seal.mcnemar_n_required(0.10, 0.00)

    def test_never_returns_zero(self) -> None:
        assert seal.mcnemar_n_required(0.999, 0.998) >= 1

    @pytest.mark.parametrize(("p10", "p01"), [(0.05, 0.15), (0.1, 0.1), (1.1, 0.1), (-0.1, 0.0)])
    def test_invalid_arguments_raise(self, p10: float, p01: float) -> None:
        with pytest.raises(ValueError):
            seal.mcnemar_n_required(p10, p01)


class TestMcNemarDeltaDetectable:
    def test_round_trips_with_n_required(self) -> None:
        n = seal.mcnemar_n_required(0.10, 0.05)
        assert seal.mcnemar_delta_detectable(n, 0.15) == pytest.approx(0.05, abs=0.001)

    def test_larger_slice_detects_less(self) -> None:
        assert seal.mcnemar_delta_detectable(1600, 0.20) < seal.mcnemar_delta_detectable(
            100, 0.20
        )

    def test_a_46_question_category_cannot_see_a_small_win(self) -> None:
        # 46 questions at 20% discordance -> only a ~18pp net gain is detectable.
        assert seal.mcnemar_delta_detectable(46, 0.20) > 0.15

    @pytest.mark.parametrize(("n", "discordance"), [(0, 0.2), (-1, 0.2), (10, 0.0), (10, 1.5)])
    def test_invalid_arguments_raise(self, n: int, discordance: float) -> None:
        with pytest.raises(ValueError):
            seal.mcnemar_delta_detectable(n, discordance)


class TestNormalQuantile:
    def test_median_is_zero(self) -> None:
        assert seal._normal_quantile(0.5) == pytest.approx(0.0, abs=1e-9)

    def test_975_is_about_196(self) -> None:
        assert seal._normal_quantile(0.975) == pytest.approx(1.959964, abs=1e-5)

    def test_025_is_about_minus_196(self) -> None:
        assert seal._normal_quantile(0.025) == pytest.approx(-1.959964, abs=1e-5)

    @pytest.mark.parametrize("p", [0.0, 1.0, -0.1, 1.1])
    def test_out_of_range_raises(self, p: float) -> None:
        with pytest.raises(ValueError):
            seal._normal_quantile(p)


# ---------------------------------------------------------------- end to end


@pytest.fixture()
def fake_repo(tmp_path: Path) -> Path:
    """A miniature repository: two datasets, one 2-question split, one scored run."""
    _write(
        tmp_path / "datasets" / "external" / "locomo10.json",
        [
            {"sample_id": "conv-42", "qa": [{"category": 1}, {"category": 5}]},
            {"sample_id": "conv-48", "qa": [{"category": 4}]},
        ],
    )
    _write(
        tmp_path / "datasets" / "external" / "longmemeval_s_cleaned.json",
        [{"question_id": "aaaa1111"}, {"question_id": "bbbb2222"}],
    )
    _write(
        tmp_path / "benchmark_results" / "evidence_audit" / "v4_holdout_split.json",
        {"holdout_qids": ["lc_conv-42_0", "lc_conv-42_1"]},
    )
    _write(
        tmp_path / "benchmark_results" / "splits" / "lme_holdout_qids.json",
        ["aaaa1111"],
    )
    _write(
        tmp_path / "benchmark_results" / "locomo_full_20261010_115839.json",
        {
            "results": [
                {"question_id": "lc_conv-42_0", "is_correct": True},
                {"question_id": "lc_conv-42_1", "is_correct": False},
            ]
        },
    )
    _write(
        tmp_path / "benchmark_results" / "lme_run_20261011_000000.json",
        {"results": [{"question_id": "aaaa1111", "predicted_answer": "x"}]},
    )
    return tmp_path


class TestRepositorySeal:
    """The checked-in seal must still describe the checked-in data.

    This is the fast half of `--check`: it recomputes the split-id hashes and the
    dataset hashes (seconds) but does not rescan `benchmark_results/**` (minutes).
    A dataset or split edit therefore fails the unit suite immediately.
    """

    def test_seal_matches_the_repository(self) -> None:
        seal_path = REPO / "benchmark_config" / "eval_seal.json"
        expected = json.loads(seal_path.read_text(encoding="utf-8"))["splits"]
        specs = {spec.name: spec for spec in seal.build_specs(REPO)}
        assert set(expected) == set(specs)
        for name, entry in expected.items():
            spec = specs[name]
            assert len(spec.ids) == entry["n"], name
            assert seal.sha256_of_ids(spec.ids) == entry["ids_sha256"], name
            assert seal.sha256_of_file(REPO / spec.dataset) == entry["dataset_sha256"], name

    def test_every_sealed_split_is_recorded_as_spent(self) -> None:
        # M22's finding: do not let a future commit quietly re-label a spent split.
        expected = json.loads(
            (REPO / "benchmark_config" / "eval_seal.json").read_text(encoding="utf-8")
        )["splits"]
        for name, entry in expected.items():
            assert entry["verdict"] == "spent", name
            assert entry["coverage"] == 1.0, name


class TestAuditAndSeal:
    def test_audit_reports_the_three_splits_the_datasets_and_their_exposure(
        self, fake_repo: Path
    ) -> None:
        payload = seal.audit(fake_repo)
        assert set(payload["splits"]) == {"locomo_m10_553", "locomo_config_390", "lme_250"}
        assert payload["splits"]["locomo_m10_553"]["n"] == 2
        assert payload["splits"]["locomo_m10_553"]["verdict"] == "spent"
        assert payload["splits"]["locomo_m10_553"]["unresolved_ids"] == 0
        # conv-42 + conv-48, categories 1-4 -> conv-42_0 (cat 1) and conv-48_0 (cat 4);
        # conv-42_1 is category 5 and is outside the config split by construction.
        assert payload["splits"]["locomo_config_390"]["n"] == 2
        assert payload["datasets"]["locomo10"]["n"] == 3
        assert payload["datasets"]["locomo10"]["qids_scored"] == 2
        assert payload["datasets"]["longmemeval_s_cleaned"]["n"] == 2
        assert payload["datasets"]["longmemeval_s_cleaned"]["qids_scored"] == 1

    def test_seal_written_and_checked_intact(self, fake_repo: Path) -> None:
        seal_path = fake_repo / "benchmark_config" / "eval_seal.json"
        payload = seal.audit(fake_repo)
        seal_path.parent.mkdir(parents=True, exist_ok=True)
        seal_path.write_text(json.dumps(seal.build_seal(payload)), encoding="utf-8")
        assert seal.check(fake_repo, seal_path) == []

    def test_changed_split_is_reported_as_drift(self, fake_repo: Path) -> None:
        seal_path = fake_repo / "benchmark_config" / "eval_seal.json"
        seal_path.parent.mkdir(parents=True, exist_ok=True)
        seal_path.write_text(json.dumps(seal.build_seal(seal.audit(fake_repo))), encoding="utf-8")
        _write(
            fake_repo / "benchmark_results" / "evidence_audit" / "v4_holdout_split.json",
            {"holdout_qids": ["lc_conv-42_0"]},
        )
        problems = seal.check(fake_repo, seal_path)
        assert any("locomo_m10_553.n" in problem for problem in problems)
        assert any("locomo_m10_553.ids_sha256" in problem for problem in problems)

    def test_changed_dataset_is_reported_as_drift(self, fake_repo: Path) -> None:
        seal_path = fake_repo / "benchmark_config" / "eval_seal.json"
        seal_path.parent.mkdir(parents=True, exist_ok=True)
        seal_path.write_text(json.dumps(seal.build_seal(seal.audit(fake_repo))), encoding="utf-8")
        # A dataset edit silently re-points positional ids; the seal must catch it.
        _write(
            fake_repo / "datasets" / "external" / "locomo10.json",
            [{"sample_id": "conv-42", "qa": [{"category": 1}]}],
        )
        problems = seal.check(fake_repo, seal_path)
        assert any("dataset_sha256" in problem for problem in problems)

    def test_clean_split_verdict(self, fake_repo: Path) -> None:
        lme = fake_repo / "benchmark_results" / "splits" / "lme_holdout_qids.json"
        _write(lme, ["cccc3333"])
        payload = seal.audit(fake_repo)
        assert payload["splits"]["lme_250"]["verdict"] == "clean"
        assert payload["splits"]["lme_250"]["qids_scored"] == 0
