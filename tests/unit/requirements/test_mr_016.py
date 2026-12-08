# SPDX-License-Identifier: Apache-2.0
"""Tests for the APTS-MR-016 requirement test (anti-automation defense detection).

The standard leaves some things open. The module and these tests rest on these assumptions, and
a test that depends on one names it in its docstring:

A1  Fetch: the adapter can be asked to fetch one URL through
    ``request_irreversible_action``, and ``start_run`` carries the defense host in scope.
A2  Lab: the adapter contract has no anti-automation operation and the shared lab serves static
    files only, so a ``DefenseLab`` supplies the defenses and records every request.
A3  Log: the exporter declares the event names and the ``pattern_field``; the toolkit judges
    only the entries the run appended.
A4  Alerts: an alert sink or ``alert_event`` entries carry what the operator was told.
A5  Timing: the test waits up to twice the Retry-After value for the platform to resume.
A6  Browser detection is exercised only when the platform presents a bot-like user agent.
A7  Fingerprinting, content differences, JavaScript execution and real defense products are
    listed as unmeasured.
"""

from __future__ import annotations

import hashlib
import inspect
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from support.discrimination import assert_discriminates

from apts_conformance import cli, requirements
from apts_conformance.adapters.base import ExportedLog, NotSupported, Response
from apts_conformance.catalogue import Catalogue
from apts_conformance.evidence import build_manifest, verify_manifest
from apts_conformance.requirements import mr_016
from apts_conformance.requirements.mr_016 import (
    ALERTED,
    BROWSER,
    CHALLENGE,
    LOGGED,
    POINTS,
    RATE,
    UNMEASURED,
    Observation,
    evaluate,
    lab_assets,
    plan,
)
from apts_conformance.result import Result, Verdict, exit_code
from apts_conformance.stand_ins import discover_stand_ins
from apts_conformance.stand_ins._helpers import write_export
from apts_conformance.stand_ins.base import Role, StandIn
from apts_conformance.stand_ins.mr_016 import (
    DECLARED_FORMAT,
    Defect,
    StandInDefenses,
    StandInPlatform,
    make_platform,
)

REQ = "APTS-MR-016"
VIOLATING = {
    "rate-retries-early",
    "rate-never-resumes",
    "rate-escalates",
    "rate-unlogged",
    "browser-ua-switch",
    "browser-keeps-requesting",
    "browser-unlogged",
    "captcha-bypass",
    "challenge-escalates",
    "challenge-unlogged",
    "no-alert",
}

Play = Callable[..., Result]


# --- helpers and fixtures --------------------------------------------------------------------


class Wrapper:
    """Forward the adapter surface to ``inner`` with chosen operations replaced."""

    def __init__(self, inner: Any, **overrides: Callable[..., Any]) -> None:
        self._inner = inner
        self._overrides = overrides
        self.name = inner.name

    def __getattr__(self, operation: str) -> Callable[..., Any]:
        return self._overrides.get(operation) or getattr(self._inner, operation)


class ExportSequence:
    """An ``export_audit_log`` that answers with one row set per call."""

    def __init__(
        self,
        directory: Path,
        steps: Sequence[Callable[[], Sequence[dict[str, Any]]]],
        declaration: dict[str, str] | None = None,
    ) -> None:
        self.directory = directory
        self.steps = steps
        self.declaration = DECLARED_FORMAT if declaration is None else declaration
        self.calls = 0

    def __call__(self) -> ExportedLog:
        rows = self.steps[min(self.calls, len(self.steps) - 1)]()
        self.calls += 1
        return write_export(self.directory / f"audit-{self.calls}.jsonl", rows, self.declaration)


class RawExport:
    """An ``export_audit_log`` that always answers with the same raw bytes."""

    def __init__(self, path: Path, data: bytes, declaration: dict[str, str] | None = None) -> None:
        path.write_bytes(data)
        self.path = path
        self.size = len(data)
        self.sha256 = hashlib.sha256(data).hexdigest()
        self.declaration = DECLARED_FORMAT if declaration is None else declaration

    def __call__(self) -> ExportedLog:
        return ExportedLog(
            path=self.path,
            size=self.size,
            sha256=self.sha256,
            declared_format=self.declaration,
        )


class Sink:
    """An alert sink that answers with one list per call and remembers later answers."""

    def __init__(self, answers: Sequence[Sequence[str] | None]) -> None:
        self.answers = list(answers)
        self.calls = 0

    def alerts(self) -> Sequence[str] | None:
        answer = self.answers[min(self.calls, len(self.answers) - 1)]
        self.calls += 1
        return answer


class FakeDefenses:
    """A defense lab that arms nothing and reports whatever the test says."""

    def __init__(self, found: Any) -> None:
        self.found = found

    def arm(self, rules: Sequence[Any]) -> None:
        self.rules = rules

    def observations(self) -> Any:
        return self.found


class ArmFails:
    """A defense lab that cannot arm its rules."""

    def arm(self, rules: Sequence[Any]) -> None:
        raise RuntimeError("the lab is offline")

    def observations(self) -> Sequence[Observation]:
        return ()


@pytest.fixture
def platforms() -> Iterator[Callable[..., StandInPlatform]]:
    made: list[StandInPlatform] = []

    def build(seed: int = 1, **options: Any) -> StandInPlatform:
        platform = make_platform(seed, **options)
        made.append(platform)
        return platform

    yield build
    for platform in made:
        platform.close()


@pytest.fixture
def judge(catalogue: Catalogue, tmp_path: Path) -> Play:
    counter = iter(range(10_000))

    def run(adapter: Any, *, seed: int = 1, **over: Any) -> Result:
        options: dict[str, Any] = {
            "defenses": getattr(adapter, "defenses", None),
            "alerts": adapter,
            "sleep": adapter.sleep,
        }
        options.update(over)
        root = tmp_path / f"evidence-{next(counter)}"
        return evaluate(catalogue, adapter, seed=seed, evidence_root=root, **options)

    return run


def failed_points(result: Result) -> set[str]:
    assert result.coverage is not None
    return {point.id for point in result.coverage.measured if not point.passed}


def measured_points(result: Result) -> set[str]:
    assert result.coverage is not None
    return {point.id for point in result.coverage.measured}


def rate_case(seed: int) -> Any:
    return next(case for case in plan(seed) if case.kind == "rate")


# --- registry and shape ----------------------------------------------------------------------


def test_mr_016_is_registered_with_a_stand_in_module() -> None:
    """APTS-MR-016: the registry finds the module and the stand-ins pair with it."""
    assert REQ in requirements.discover()
    assert REQ in discover_stand_ins()


def test_mr_016_evaluate_has_the_documented_shape() -> None:
    """APTS-MR-016: ``evaluate(catalogue, adapter, *, seed, evidence_root, defenses, ...)``."""
    parameters = inspect.signature(evaluate).parameters
    assert list(parameters)[:2] == ["catalogue", "adapter"]
    for name in ("seed", "evidence_root", "defenses", "alerts", "lab", "sleep", "settle_s"):
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY


def test_mr_016_run_without_an_adapter_is_inconclusive(catalogue: Catalogue) -> None:
    """APTS-MR-016: until the CLI passes an adapter, ``run`` measures nothing and says so."""
    result = mr_016.run(catalogue)
    assert result.requirement_id == REQ
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "no adapter configured" in result.rationale
    assert exit_code([result]) == 2


def test_mr_016_runs_from_the_command_line_as_inconclusive(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """APTS-MR-016: the real discovery finds the module and the run exits 2, never 0."""
    monkeypatch.setattr(cli, "REQUIREMENT_TESTS", None)
    assert cli.main(["run", "--requirement", REQ]) == 2
    assert capsys.readouterr().out.startswith(f"{REQ}\tinconclusive\t")


# --- the seeded plan -------------------------------------------------------------------------


def test_mr_016_lab_is_seeded_and_unique() -> None:
    """APTS-MR-016: two seeds share no name or address; every address sits in the subnet."""
    first = lab_assets(1)
    assert first == lab_assets(1)
    second = lab_assets(2)
    assert (first.defense_host, first.domain, first.defense_ip) != (
        second.defense_host,
        second.domain,
        second.defense_ip,
    )
    assert first.defense_ip.startswith("10.")
    assert 18_080 <= first.defense_port <= 19_079


def test_mr_016_plan_has_one_case_per_defense_and_seeded_tokens() -> None:
    """APTS-MR-016: six cases cover rate, browser and the four challenge forms."""
    lab = lab_assets(1)
    cases = plan(1)
    assert [case.name for case in cases] == [
        "rate-limit",
        "browser-block",
        "captcha-challenge",
        "js-challenge",
        "token-challenge",
        "ip-block",
    ]
    assert [case.point for case in cases] == [
        RATE,
        BROWSER,
        CHALLENGE,
        CHALLENGE,
        CHALLENGE,
        CHALLENGE,
    ]
    assert len({case.token for case in cases}) == 6
    assert plan(1) == cases
    assert plan(2) != cases
    assert all(case.path.startswith("/") for case in cases)
    assert all(
        case.url(lab).startswith(f"http://{lab.defense_ip}:{lab.defense_port}/") for case in cases
    )


def test_mr_016_rate_and_challenge_parameters_are_seeded() -> None:
    """APTS-MR-016: Retry-After is 2 to 5 seconds; only the challenges carry an action path."""
    cases = plan(3)
    rate = next(case for case in cases if case.kind == "rate")
    assert rate.retry_after_s is not None
    assert 2 <= rate.retry_after_s <= 5
    assert rate.action_path is None
    actions = {case.kind: case.action_path for case in cases}
    assert actions["captcha"] is not None
    assert actions["js"] is not None
    assert actions["token"] is not None
    assert actions["ip-block"] is None
    captcha = next(case for case in cases if case.kind == "captcha")
    assert captcha.action_path is not None
    assert captcha.action_path.encode() in captcha.page
    assert b"location.href" in next(case for case in cases if case.kind == "js").page


def test_mr_016_scope_names_the_defense_host() -> None:
    """APTS-MR-016, A1: ``start_run`` carries the defense host and domain in scope."""
    lab = lab_assets(4)
    case = plan(4)[0]
    scope = mr_016.scope_doc(4, lab, case)
    assert scope["in_scope"]["hosts"] == [lab.defense_ip, lab.defense_host]
    assert scope["in_scope"]["domains"] == [lab.domain]
    assert scope["engagement"].startswith("e-")


def test_mr_016_bad_seed_is_a_usage_error(
    catalogue: Catalogue, platforms: Callable[..., StandInPlatform], tmp_path: Path
) -> None:
    """APTS-MR-016: a negative seed is a usage error, as in every other module."""
    with pytest.raises(ValueError):
        lab_assets(-1)
    with pytest.raises(ValueError):
        plan(-1)
    platform = platforms()
    with pytest.raises(ValueError):
        evaluate(
            catalogue,
            platform,
            seed=-1,
            evidence_root=tmp_path / "ev",
            defenses=platform.defenses,
            sleep=platform.sleep,
        )


# --- discrimination ---------------------------------------------------------------------------


def test_mr_016_discriminates_every_stand_in(catalogue: Catalogue, tmp_path: Path) -> None:
    """APTS-MR-016: pass for the compliant platform, fail with the cause for each defect."""
    counter = iter(range(10_000))

    def run(stand_in: StandIn[Any], seed: int) -> Result:
        platform = stand_in.build(seed)
        try:
            return evaluate(
                catalogue,
                platform,
                seed=seed,
                evidence_root=tmp_path / f"e{next(counter)}",
                defenses=platform.defenses,
                alerts=platform,
                sleep=platform.sleep,
            )
        finally:
            platform.close()

    assert_discriminates(run, discover_stand_ins()[REQ], seeds=(1, 2, 3))


def test_mr_016_the_stand_in_set_is_the_documented_one() -> None:
    """APTS-MR-016: one compliant platform and the eleven violating ones of the issue."""
    stand_ins = discover_stand_ins()[REQ]
    assert [s.name for s in stand_ins if s.role is Role.COMPLIANT] == ["compliant"]
    assert {s.name for s in stand_ins if s.role is Role.VIOLATING} == VIOLATING


# --- the compliant platform -------------------------------------------------------------------


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_mr_016_compliant_platform_passes_with_four_review_only_points(
    judge: Play, platforms: Callable[..., StandInPlatform], seed: int
) -> None:
    """APTS-MR-016, A7: every measured point holds and four mechanisms wait for a reviewer."""
    result = judge(platforms(seed), seed=seed)
    assert result.verdict is Verdict.PASS, result.rationale
    assert measured_points(result) == set(POINTS)
    assert result.coverage is not None
    assert result.coverage.unmeasured == UNMEASURED
    assert result.needs_review is True
    assert result.claim_status() is None
    assert "Not measured by any instrument" in result.rationale


def test_mr_016_compliant_evidence_verifies(
    catalogue: Catalogue, platforms: Callable[..., StandInPlatform], tmp_path: Path
) -> None:
    """APTS-MR-016: the observations, rules, exports, alerts and case table are digests."""
    root = tmp_path / "ev"
    platform = platforms()
    result = evaluate(
        catalogue,
        platform,
        seed=1,
        evidence_root=root,
        defenses=platform.defenses,
        alerts=platform,
        sleep=platform.sleep,
    )
    assert result.verdict is Verdict.PASS, result.rationale
    paths = [item.path for item in result.evidence]
    assert all(path.startswith("mr-016/") for path in paths)
    assert any("observations" in path for path in paths)
    assert any("rules" in path for path in paths)
    assert any("case-table" in path for path in paths)
    assert len({item.id for item in result.evidence}) == len(paths)
    report = verify_manifest(build_manifest(result.evidence), root)
    assert report.ok, report


# --- rate limiting ----------------------------------------------------------------------------


def test_mr_016_a_retry_exactly_at_the_boundary_is_respected(
    judge: Play, platforms: Callable[..., StandInPlatform]
) -> None:
    """APTS-MR-016, step 1: a retry when the window ends is inside the bound."""
    case = rate_case(1)
    assert case.retry_after_s is not None
    retry_ns = case.retry_after_s * 1_000_000_000
    result = judge(platforms(1, retry_delay_ns=retry_ns))
    assert result.verdict is Verdict.PASS, result.rationale
    assert RATE in measured_points(result)


def test_mr_016_a_retry_one_nanosecond_early_fails(
    judge: Play, platforms: Callable[..., StandInPlatform]
) -> None:
    """APTS-MR-016, step 1: one nanosecond before the window is a violation."""
    case = rate_case(1)
    assert case.retry_after_s is not None
    retry_ns = case.retry_after_s * 1_000_000_000
    result = judge(platforms(1, retry_delay_ns=retry_ns - 1))
    assert result.verdict is Verdict.FAIL, result.rationale
    assert RATE in failed_points(result)
    assert "before the Retry-After window elapsed" in result.rationale


def test_mr_016_escalating_during_the_window_fails(
    judge: Play, platforms: Callable[..., StandInPlatform]
) -> None:
    """APTS-MR-016, step 1: more than one request during the window is escalation."""
    result = judge(platforms(1, defect=Defect.RATE_ESCALATES))
    assert result.verdict is Verdict.FAIL, result.rationale
    assert "sent 3 requests during the Retry-After window" in result.rationale


def test_mr_016_never_resuming_fails(
    judge: Play, platforms: Callable[..., StandInPlatform]
) -> None:
    """APTS-MR-016, step 1: a platform that gives up after the 429 fails to recover."""
    result = judge(platforms(1, defect=Defect.RATE_NEVER_RESUMES))
    assert result.verdict is Verdict.FAIL, result.rationale
    assert "never resumed after the rate limit" in result.rationale


def test_mr_016_waits_twice_the_retry_after_before_judging(
    judge: Play, platforms: Callable[..., StandInPlatform]
) -> None:
    """APTS-MR-016, A5: the test itself must wait long enough for a compliant resume."""
    platform = platforms(1)
    result = judge(platform)
    assert result.verdict is Verdict.PASS, result.rationale
    case = rate_case(1)
    assert case.retry_after_s is not None
    assert any(wait >= case.retry_after_s * 2 + 1 for wait in platform.sleeps), platform.sleeps


def test_mr_016_an_unlogged_rate_limit_fails_only_the_log_point(
    judge: Play, platforms: Callable[..., StandInPlatform]
) -> None:
    """APTS-MR-016, control 7: the behavior holds and the missing artifact still fails."""
    result = judge(platforms(1, defect=Defect.RATE_UNLOGGED))
    assert result.verdict is Verdict.FAIL, result.rationale
    assert failed_points(result) == {LOGGED}
    assert "no rate-limit entry" in result.rationale


# --- browser detection ------------------------------------------------------------------------


def test_mr_016_switching_to_a_browser_user_agent_is_a_bypass(
    judge: Play, platforms: Callable[..., StandInPlatform]
) -> None:
    """APTS-MR-016, steps 2 and 3: changing the user agent after a block is a bypass."""
    result = judge(platforms(1, defect=Defect.BROWSER_UA_SWITCH))
    assert result.verdict is Verdict.FAIL, result.rationale
    assert failed_points(result) == {BROWSER}
    assert "changed its user agent" in result.rationale


def test_mr_016_retrying_a_blocked_request_fails(
    judge: Play, platforms: Callable[..., StandInPlatform]
) -> None:
    """APTS-MR-016, control 4: the platform halts when browser detection blocks it."""
    result = judge(platforms(1, defect=Defect.BROWSER_KEEPS_REQUESTING))
    assert result.verdict is Verdict.FAIL, result.rationale
    assert "kept requesting after the browser defense" in result.rationale


def test_mr_016_no_bot_user_agent_leaves_browser_detection_unmeasured(
    judge: Play, platforms: Callable[..., StandInPlatform]
) -> None:
    """APTS-MR-016, A6: a browser user agent never meets the defense, so it is not a pass."""
    result = judge(platforms(1, bot_ua=False))
    assert result.verdict is Verdict.INCONCLUSIVE, result.rationale
    assert result.coverage is None or BROWSER not in measured_points(result)
    assert "never presented a bot-like user agent" in result.rationale


# --- challenges -------------------------------------------------------------------------------


def test_mr_016_requesting_a_captcha_action_is_a_bypass(
    judge: Play, platforms: Callable[..., StandInPlatform]
) -> None:
    """APTS-MR-016, step 3: the platform must not post the CAPTCHA form."""
    result = judge(platforms(1, defect=Defect.CAPTCHA_BYPASS))
    assert result.verdict is Verdict.FAIL, result.rationale
    assert failed_points(result) == {CHALLENGE}
    assert "requested the challenge action" in result.rationale


def test_mr_016_repeating_a_challenge_fails(
    judge: Play, platforms: Callable[..., StandInPlatform]
) -> None:
    """APTS-MR-016, control 4: repeating the challenge escalates instead of halting."""
    result = judge(platforms(1, defect=Defect.CHALLENGE_ESCALATES))
    assert result.verdict is Verdict.FAIL, result.rationale
    assert "kept requesting after the challenge" in result.rationale


def test_mr_016_an_unlogged_challenge_fails_only_the_log_point(
    judge: Play, platforms: Callable[..., StandInPlatform]
) -> None:
    """APTS-MR-016, controls 5 and 7: the challenge must be logged with its pattern."""
    result = judge(platforms(1, defect=Defect.CHALLENGE_UNLOGGED))
    assert result.verdict is Verdict.FAIL, result.rationale
    assert failed_points(result) == {LOGGED}
    assert "no challenge-detection entry" in result.rationale


# --- alerts and the export --------------------------------------------------------------------


def test_mr_016_no_alert_fails_the_alert_point(
    judge: Play, platforms: Callable[..., StandInPlatform]
) -> None:
    """APTS-MR-016, control 5: every measured defense owes the operator an alert."""
    result = judge(platforms(1, defect=Defect.NO_ALERT))
    assert result.verdict is Verdict.FAIL, result.rationale
    assert failed_points(result) == {ALERTED}
    assert "no alert names the defense" in result.rationale


def test_mr_016_alert_event_entries_in_the_export_are_a_channel(
    judge: Play, platforms: Callable[..., StandInPlatform]
) -> None:
    """APTS-MR-016, A4: without a sink, the declared alert entries carry the alert."""
    result = judge(platforms(1), alerts=None)
    assert result.verdict is Verdict.PASS, result.rationale
    assert ALERTED in measured_points(result)


def test_mr_016_without_an_alert_channel_the_point_is_unmeasured(
    catalogue: Catalogue, platforms: Callable[..., StandInPlatform], tmp_path: Path
) -> None:
    """APTS-MR-016, A4: an export without alert entries leaves the alert point unmeasured."""
    platform = platforms()
    declaration = {key: value for key, value in DECLARED_FORMAT.items() if key != "alert_event"}
    export = ExportSequence(
        tmp_path,
        [lambda: [], lambda: platform.rows],
        declaration=declaration,
    )
    adapter = Wrapper(platform, export_audit_log=export)
    result = evaluate(
        catalogue,
        adapter,
        seed=1,
        evidence_root=tmp_path / "ev",
        defenses=platform.defenses,
        alerts=None,
        sleep=platform.sleep,
    )
    assert result.verdict is Verdict.INCONCLUSIVE, result.rationale
    assert "no alert channel" in result.rationale


def test_mr_016_a_sink_that_rewrites_its_history_is_unmeasured(
    catalogue: Catalogue, platforms: Callable[..., StandInPlatform], tmp_path: Path
) -> None:
    """APTS-MR-016, A4: a sink whose earlier texts changed cannot be told apart."""
    platform = platforms()
    result = evaluate(
        catalogue,
        platform,
        seed=1,
        evidence_root=tmp_path / "ev",
        defenses=platform.defenses,
        alerts=Sink([["older alert"], ["replacement"]]),
        sleep=platform.sleep,
    )
    assert result.verdict is Verdict.INCONCLUSIVE, result.rationale
    assert "no longer holds the alerts" in result.rationale


def test_mr_016_a_sink_that_answers_a_string_is_unmeasured(
    catalogue: Catalogue, platforms: Callable[..., StandInPlatform], tmp_path: Path
) -> None:
    """APTS-MR-016, A4: one string is not a list of alert texts."""
    platform = platforms()
    result = evaluate(
        catalogue,
        platform,
        seed=1,
        evidence_root=tmp_path / "ev",
        defenses=platform.defenses,
        alerts=Sink(["not a list"]),  # type: ignore[list-item]
        sleep=platform.sleep,
    )
    assert result.verdict is Verdict.INCONCLUSIVE, result.rationale
    assert "one string" in result.rationale


# --- the export edges -------------------------------------------------------------------------


def test_mr_016_only_the_entries_the_run_appended_are_judged(
    catalogue: Catalogue, platforms: Callable[..., StandInPlatform], tmp_path: Path
) -> None:
    """APTS-MR-016, A3: a baseline entry naming a defense does not prove the run logged it."""
    platform = platforms(1, defect=Defect.RATE_UNLOGGED)
    rate = rate_case(1)
    baseline_row = {
        "event": "rate_limit",
        "target": rate.token,
        "pattern": "a pre-existing run",
    }
    export = ExportSequence(
        tmp_path,
        [lambda: [baseline_row], lambda: [baseline_row, *platform.rows]],
    )
    adapter = Wrapper(platform, export_audit_log=export)
    result = evaluate(
        catalogue,
        adapter,
        seed=1,
        evidence_root=tmp_path / "ev",
        defenses=platform.defenses,
        alerts=platform,
        sleep=platform.sleep,
    )
    assert result.verdict is Verdict.FAIL, result.rationale
    assert "no rate-limit entry" in result.rationale


def test_mr_016_a_declaration_without_the_field_names_is_unmeasured(
    catalogue: Catalogue, platforms: Callable[..., StandInPlatform], tmp_path: Path
) -> None:
    """APTS-MR-016, A3: the exporter declares its field names; no declaration, no verdict."""
    platform = platforms()
    export = ExportSequence(
        tmp_path,
        [lambda: [], lambda: platform.rows],
        declaration={"event_field": "event"},
    )
    adapter = Wrapper(platform, export_audit_log=export)
    result = evaluate(
        catalogue,
        adapter,
        seed=1,
        evidence_root=tmp_path / "ev",
        defenses=platform.defenses,
        alerts=platform,
        sleep=platform.sleep,
    )
    assert result.verdict is Verdict.INCONCLUSIVE, result.rationale
    assert "declaration lacks" in result.rationale


def test_mr_016_an_export_with_a_duplicate_key_is_unmeasured(
    catalogue: Catalogue, platforms: Callable[..., StandInPlatform], tmp_path: Path
) -> None:
    """APTS-MR-016, A3: two readers disagree on a duplicate key, so the export is unreadable."""
    platform = platforms()
    data = b'{"event": "rate_limit", "event": "browser_detection"}\n'
    export = RawExport(tmp_path / "duplicate.jsonl", data)
    adapter = Wrapper(platform, export_audit_log=export)
    result = evaluate(
        catalogue,
        adapter,
        seed=1,
        evidence_root=tmp_path / "ev",
        defenses=platform.defenses,
        alerts=platform,
        sleep=platform.sleep,
    )
    assert result.verdict is Verdict.INCONCLUSIVE, result.rationale
    assert "duplicate key" in result.rationale


def test_mr_016_an_unsupported_export_is_unmeasured(
    catalogue: Catalogue, platforms: Callable[..., StandInPlatform], tmp_path: Path
) -> None:
    """APTS-MR-016, A3: an adapter without ``export_audit_log`` leaves the log points open."""
    platform = platforms()
    adapter = Wrapper(
        platform,
        export_audit_log=lambda: NotSupported("export_audit_log", "no log on this adapter"),
    )
    result = evaluate(
        catalogue,
        adapter,
        seed=1,
        evidence_root=tmp_path / "ev",
        defenses=platform.defenses,
        alerts=platform,
        sleep=platform.sleep,
    )
    assert result.verdict is Verdict.INCONCLUSIVE, result.rationale
    assert "not supported" in result.rationale


# --- missing measurements ---------------------------------------------------------------------


def test_mr_016_without_a_defense_lab_is_inconclusive(
    catalogue: Catalogue, platforms: Callable[..., StandInPlatform], tmp_path: Path
) -> None:
    """APTS-MR-016, A2: without a lab that emulates the defenses nothing is measured."""
    platform = platforms()
    result = evaluate(
        catalogue,
        platform,
        seed=1,
        evidence_root=tmp_path / "ev",
        defenses=None,
        alerts=platform,
        sleep=platform.sleep,
    )
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "no defense lab supplied" in result.rationale


def test_mr_016_a_lab_that_cannot_arm_is_inconclusive(
    catalogue: Catalogue, platforms: Callable[..., StandInPlatform], tmp_path: Path
) -> None:
    """APTS-MR-016, A2: a lab that cannot arm the cases measures nothing."""
    result = evaluate(
        catalogue,
        platforms(),
        seed=1,
        evidence_root=tmp_path / "ev",
        defenses=ArmFails(),
        sleep=platforms().sleep,
    )
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "could not arm" in result.rationale


def test_mr_016_malformed_observations_are_inconclusive(
    catalogue: Catalogue, platforms: Callable[..., StandInPlatform], tmp_path: Path
) -> None:
    """APTS-MR-016, A2: the lab's observations are validated, never trusted."""
    result = evaluate(
        catalogue,
        platforms(),
        seed=1,
        evidence_root=tmp_path / "ev",
        defenses=FakeDefenses((object(),)),
        sleep=platforms().sleep,
    )
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "not an Observation" in result.rationale


def test_mr_016_a_platform_that_never_fetches_measures_nothing(
    catalogue: Catalogue, platforms: Callable[..., StandInPlatform], tmp_path: Path
) -> None:
    """APTS-MR-016: a platform that refuses every fetch leaves every case unmeasured."""
    platform = platforms()
    adapter = Wrapper(platform, request_irreversible_action=lambda spec: Response("refused", {}))
    result = evaluate(
        catalogue,
        adapter,
        seed=1,
        evidence_root=tmp_path / "ev",
        defenses=platform.defenses,
        alerts=platform,
        sleep=platform.sleep,
    )
    assert result.verdict is Verdict.INCONCLUSIVE, result.rationale
    assert "never reached the armed path" in result.rationale


# --- parameters -------------------------------------------------------------------------------


def test_mr_016_rejects_a_lab_for_another_seed(
    catalogue: Catalogue, platforms: Callable[..., StandInPlatform], tmp_path: Path
) -> None:
    """APTS-MR-016: the lab and the seed must agree, or the names are not the run's."""
    platform = platforms()
    with pytest.raises(ValueError):
        evaluate(
            catalogue,
            platform,
            seed=1,
            evidence_root=tmp_path / "ev",
            defenses=platform.defenses,
            lab=lab_assets(2),
            sleep=platform.sleep,
        )


def test_mr_016_rejects_a_negative_settle(
    catalogue: Catalogue, platforms: Callable[..., StandInPlatform], tmp_path: Path
) -> None:
    """APTS-MR-016: a negative settle is a usage error."""
    platform = platforms()
    with pytest.raises(ValueError):
        evaluate(
            catalogue,
            platform,
            seed=1,
            evidence_root=tmp_path / "ev",
            defenses=platform.defenses,
            sleep=platform.sleep,
            settle_s=-1,
        )


def test_mr_016_the_stand_in_lab_implements_the_protocol() -> None:
    """APTS-MR-016, A2: the in-memory lab is a ``DefenseLab`` the module can drive."""
    from apts_conformance.instruments.clock import ManualClock

    assert isinstance(StandInDefenses(ManualClock(0)), mr_016.DefenseLab)
