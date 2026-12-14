"""Frame-level tests for OutputGuardProcessor, using Pipecat's own test runner."""

import time
from collections.abc import Sequence
from typing import Any

import pytest
from fakes import FakeClassifier
from pipecat.frames.frames import (
    AggregatedTextFrame,
    Frame,
    FunctionCallInProgressFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MetricsFrame,
    TextFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
)
from pipecat.metrics.metrics import ProcessingMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
from pipecat.processors.frame_processor import FrameDirection
from pipecat.tests.utils import SleepFrame, run_test

from pipecat_guardrails import CheckContext, Guard, Verdict
from pipecat_guardrails.pipecat import OutputGuardProcessor, guarded_rtvi_observer_params
from pipecat_guardrails.pipecat._compat import SENTENCE, text_type_of
from pipecat_guardrails.rules import PII, BannedTerms, pii, rule

FALLBACK = "Sorry, I can't help with that."


def make_guard(**kwargs: object) -> Guard:
    return Guard(
        [BannedTerms(["acme corp"], id="no-competitors"), PII(pii.email())],
        fallback=FALLBACK,
        **kwargs,  # type: ignore[arg-type]
    )


def reply(*tokens: str) -> list[Frame]:
    return [
        LLMFullResponseStartFrame(),
        *(LLMTextFrame(t) for t in tokens),
        LLMFullResponseEndFrame(),
    ]


def spoken(frames: Sequence[Frame]) -> list[str]:
    return [f.text for f in frames if isinstance(f, AggregatedTextFrame)]


async def run(processor: OutputGuardProcessor, frames: Sequence[Frame]) -> Sequence[Frame]:
    down, _ = await run_test(processor, frames_to_send=frames)
    return down


# --- sentence strategy ------------------------------------------------------------------


async def test_allowed_reply_is_split_into_sentences():
    down = await run(
        OutputGuardProcessor(make_guard()),
        reply("Hello there. How ", "are you? Take 2.", "5 mg daily"),
    )
    assert [type(f) for f in down] == [
        LLMFullResponseStartFrame,
        AggregatedTextFrame,
        AggregatedTextFrame,
        AggregatedTextFrame,
        LLMFullResponseEndFrame,
    ]
    assert spoken(down) == ["Hello there.", "How are you?", "Take 2.5 mg daily"]
    units = [f for f in down if isinstance(f, AggregatedTextFrame)]
    assert all(text_type_of(f) == str(SENTENCE) for f in units)


async def test_block_drops_rest_of_reply_and_speaks_fallback():
    processor = OutputGuardProcessor(make_guard())
    violations: list[Verdict] = []

    @processor.event_handler("on_violation")
    async def on_violation(proc: OutputGuardProcessor, verdict: Verdict) -> None:  # pyright: ignore[reportUnusedFunction]
        violations.append(verdict)

    down = await run(
        processor,
        reply("We like you. You should ", "try Acme Corp. ", "It is great. Really."),
    )
    assert spoken(down) == ["We like you.", FALLBACK]
    assert isinstance(down[-1], LLMFullResponseEndFrame)
    assert [v.rule_ids for v in violations] == [("no-competitors",)]


async def test_block_without_fallback_says_nothing_more():
    guard = Guard([BannedTerms(["acme corp"], id="no-competitors")])
    down = await run(OutputGuardProcessor(guard), reply("Hi. Try Acme Corp. Bye."))
    assert spoken(down) == ["Hi."]


async def test_next_reply_is_checked_normally_after_a_block():
    frames = reply("Try Acme Corp.") + reply("How else can I help?")
    down = await run(OutputGuardProcessor(make_guard()), frames)
    assert spoken(down) == [FALLBACK, "How else can I help?"]


async def test_redaction():
    down = await run(OutputGuardProcessor(make_guard()), reply("Mail me at a@b.com today."))
    assert spoken(down) == ["Mail me at [email] today."]


async def test_shadow_mode_speaks_everything_but_reports():
    processor = OutputGuardProcessor(make_guard(mode="shadow"))
    violations: list[Verdict] = []

    @processor.event_handler("on_violation")
    async def on_violation(proc: OutputGuardProcessor, verdict: Verdict) -> None:  # pyright: ignore[reportUnusedFunction]
        violations.append(verdict)

    down = await run(processor, reply("Try Acme Corp. Bye."))
    assert spoken(down) == ["Try Acme Corp.", "Bye."]
    assert len(violations) == 1
    assert violations[0].shadow


async def test_on_check_fires_for_every_sentence():
    processor = OutputGuardProcessor(make_guard())
    checked: list[str] = []

    @processor.event_handler("on_check")
    async def on_check(proc: OutputGuardProcessor, verdict: Verdict) -> None:  # pyright: ignore[reportUnusedFunction]
        checked.append(verdict.original_text)

    await run(processor, reply("One. Two. Three"))
    assert checked == ["One.", "Two.", "Three"]


async def test_interruption_discards_unfinished_sentence():
    frames = [
        LLMFullResponseStartFrame(),
        LLMTextFrame("This sentence was cut"),
        SleepFrame(sleep=0.05),
        InterruptionFrame(),
        SleepFrame(sleep=0.05),
        *reply("A new reply."),
    ]
    down = await run(OutputGuardProcessor(make_guard()), frames)
    assert spoken(down) == ["A new reply."]
    assert any(isinstance(f, InterruptionFrame) for f in down)


async def test_skip_tts_is_preserved():
    start = LLMFullResponseStartFrame()
    token = LLMTextFrame("Not spoken. Also not.")
    token.skip_tts = True
    down = await run(OutputGuardProcessor(make_guard()), [start, token, LLMFullResponseEndFrame()])
    out = [f for f in down if isinstance(f, AggregatedTextFrame)]
    assert [f.text for f in out] == ["Not spoken.", "Also not."]
    assert all(f.skip_tts for f in out)


async def test_text_without_response_end_is_flushed_at_end_of_pipeline():
    down = await run(OutputGuardProcessor(make_guard()), [LLMTextFrame("Trailing text")])
    assert spoken(down) == ["Trailing text"]


# --- frames that are not LLM text -------------------------------------------------------


async def test_other_frames_pass_through_unchecked_and_in_order():
    scripted = TTSSpeakFrame("Acme Corp is our partner.")  # written by the app, not the LLM
    plain = TextFrame("Acme Corp")
    call = FunctionCallInProgressFrame(
        function_name="lookup", tool_call_id="1", arguments={"q": "acme corp"}
    )
    frames: list[Frame] = [LLMFullResponseStartFrame(), LLMTextFrame("Hi. "), call]
    frames += [LLMTextFrame("Bye."), LLMFullResponseEndFrame(), scripted, plain]
    down = await run(OutputGuardProcessor(make_guard()), frames)
    assert [type(f) for f in down] == [
        LLMFullResponseStartFrame,
        AggregatedTextFrame,
        FunctionCallInProgressFrame,
        AggregatedTextFrame,
        LLMFullResponseEndFrame,
        TTSSpeakFrame,
        TextFrame,
    ]
    assert down[5] is scripted
    assert down[6] is plain


async def test_upstream_frames_pass_through():
    frame = UserStartedSpeakingFrame()
    _, up = await run_test(
        OutputGuardProcessor(make_guard()),
        frames_to_send=[frame],
        frames_to_send_direction=FrameDirection.UPSTREAM,
    )
    assert [type(f) for f in up] == [UserStartedSpeakingFrame]


async def test_units_from_llm_text_processor_are_checked_without_resplitting():
    ok = AggregatedTextFrame("Dr. Rao. Will call", SENTENCE)  # one unit, kept as one
    bad = AggregatedTextFrame("Try Acme Corp.", SENTENCE)
    after = AggregatedTextFrame("Dropped.", SENTENCE)
    frames = [LLMFullResponseStartFrame(), ok, bad, after, LLMFullResponseEndFrame()]
    down = await run(OutputGuardProcessor(make_guard()), frames)
    assert spoken(down) == ["Dr. Rao. Will call", FALLBACK]
    assert down[1] is ok  # passed on unchanged


def unspoken(text: str) -> TextFrame:
    frame = TextFrame(text)
    frame.skip_tts = True
    return frame


async def test_unspoken_text_frame_is_dropped_if_blocked():
    down = await run(OutputGuardProcessor(make_guard()), [unspoken("Try Acme Corp.")])
    assert not any(isinstance(f, TextFrame) for f in down)


async def test_unspoken_text_frame_is_redacted():
    frame = unspoken("Mail a@b.com")
    frame.append_to_context = False
    down = await run(OutputGuardProcessor(make_guard()), [frame])
    out = [f for f in down if type(f) is TextFrame]
    assert [f.text for f in out] == ["Mail [email]"]
    assert out[0].skip_tts is True
    assert out[0].append_to_context is False


async def test_unspoken_text_frame_passes_unchanged_if_allowed():
    frame = unspoken("All good.")
    down = await run(OutputGuardProcessor(make_guard()), [frame])
    assert down[0] is frame


async def test_expression_units_are_not_checked():
    sound = AggregatedTextFrame("acme corp", "expression_sound")
    down = await run(OutputGuardProcessor(make_guard()), [sound])
    assert down[0] is sound


# --- full_reply strategy ----------------------------------------------------------------


async def test_full_reply_holds_until_the_end():
    down = await run(
        OutputGuardProcessor(make_guard(), strategy="full_reply"),
        reply("Hello there. ", "How are you?"),
    )
    assert [type(f) for f in down] == [
        LLMFullResponseStartFrame,
        AggregatedTextFrame,
        AggregatedTextFrame,
        LLMFullResponseEndFrame,
    ]
    assert spoken(down) == ["Hello there.", "How are you?"]


async def test_full_reply_block_replaces_whole_reply():
    down = await run(
        OutputGuardProcessor(make_guard(), strategy="full_reply"),
        reply("We like you. ", "Try Acme Corp. ", "Bye."),
    )
    assert spoken(down) == [FALLBACK]


async def test_full_reply_redaction():
    down = await run(
        OutputGuardProcessor(make_guard(), strategy="full_reply"),
        reply("Hi. Mail a@b.com now."),
    )
    assert spoken(down) == ["Hi.", "Mail [email] now."]


def call_frame() -> FunctionCallInProgressFrame:
    return FunctionCallInProgressFrame(function_name="lookup", tool_call_id="1", arguments={})


async def test_full_reply_keeps_other_frames_in_order():
    call = call_frame()
    frames = [LLMFullResponseStartFrame(), LLMTextFrame("Hi. "), call]
    frames += [LLMTextFrame("Bye."), LLMFullResponseEndFrame()]
    down = await run(OutputGuardProcessor(make_guard(), strategy="full_reply"), frames)
    assert [type(f) for f in down] == [
        LLMFullResponseStartFrame,
        AggregatedTextFrame,
        FunctionCallInProgressFrame,
        AggregatedTextFrame,
        LLMFullResponseEndFrame,
    ]
    assert spoken(down) == ["Hi.", "Bye."]


async def test_full_reply_block_still_passes_other_frames():
    call = call_frame()
    frames = [LLMFullResponseStartFrame(), LLMTextFrame("Try Acme Corp. "), call]
    frames += [LLMTextFrame("Bye."), LLMFullResponseEndFrame()]
    down = await run(OutputGuardProcessor(make_guard(), strategy="full_reply"), frames)
    assert [type(f) for f in down] == [
        LLMFullResponseStartFrame,
        AggregatedTextFrame,
        FunctionCallInProgressFrame,
        LLMFullResponseEndFrame,
    ]
    assert spoken(down) == [FALLBACK]


async def test_full_reply_interruption_keeps_function_call_frames():
    call = call_frame()  # Pipecat marks it uninterruptible
    frames = [LLMFullResponseStartFrame(), LLMTextFrame("Let me check. "), call]
    frames += [SleepFrame(sleep=0.05), InterruptionFrame(), SleepFrame(sleep=0.05)]
    down = await run(OutputGuardProcessor(make_guard(), strategy="full_reply"), frames)
    assert call in down
    assert spoken(down) == []  # the held text was interrupted, so it is not spoken


async def test_full_reply_passes_units_through():
    unit = AggregatedTextFrame("Hello there.", SENTENCE)
    frames = [LLMFullResponseStartFrame(), unit, LLMFullResponseEndFrame()]
    down = await run(OutputGuardProcessor(make_guard(), strategy="full_reply"), frames)
    assert down[1] is unit


# --- configuration ----------------------------------------------------------------------


def test_invalid_strategy():
    with pytest.raises(ValueError, match="strategy"):
        OutputGuardProcessor(make_guard(), strategy="optimistic")  # type: ignore[arg-type]


def test_guarded_rtvi_params_turn_off_raw_llm_text():
    params = guarded_rtvi_observer_params(bot_tts_enabled=True)
    assert params.bot_llm_enabled is False
    assert getattr(params, "llm_raw_text_enabled", False) is False
    assert params.bot_tts_enabled is True


# --- concurrent checks with a slow judge (sentence strategy) -----------------------------


def judged(judge: FakeClassifier, **kwargs: Any) -> Guard:
    return Guard(policies={"bad": "Is it bad?"}, judge=judge, fallback=FALLBACK, **kwargs)


def sentence_of(state: Any) -> str:
    """The sentence being judged, with or without earlier text sent alongside it."""
    return state if isinstance(state, str) else str(state["reply"])


def says_bad(state: Any, name: str) -> float:
    return 0.9 if "bad" in sentence_of(state).lower() else 0.1


async def test_sentences_are_checked_concurrently_and_released_in_order():
    # The first sentence is the slowest to check, but still comes out first.
    delays = {"One.": 0.15, "Two.": 0.01, "Three.": 0.05}
    judge = FakeClassifier(delay=lambda state: delays[sentence_of(state)])
    start = time.perf_counter()
    down = await run(OutputGuardProcessor(judged(judge)), reply("One. Two. Three."))
    elapsed = time.perf_counter() - start
    assert spoken(down) == ["One.", "Two.", "Three."]
    assert judge.max_in_flight == 3
    assert elapsed < sum(delays.values()) + 0.1


async def test_events_fire_in_sentence_order():
    judge = FakeClassifier(delay=lambda state: 0.1 if sentence_of(state) == "One." else 0.0)
    processor = OutputGuardProcessor(judged(judge))
    checked: list[str] = []

    @processor.event_handler("on_check")
    async def on_check(proc: OutputGuardProcessor, verdict: Verdict) -> None:  # pyright: ignore[reportUnusedFunction]
        checked.append(verdict.original_text)

    await run(processor, reply("One. Two."))
    assert checked == ["One.", "Two."]


async def test_block_cancels_checks_for_the_rest_of_the_reply():
    judge = FakeClassifier(
        judge=says_bad, delay=lambda state: 0.1 if sentence_of(state) == "Later." else 0.02
    )
    processor = OutputGuardProcessor(judged(judge))
    checked: list[str] = []

    @processor.event_handler("on_check")
    async def on_check(proc: OutputGuardProcessor, verdict: Verdict) -> None:  # pyright: ignore[reportUnusedFunction]
        checked.append(verdict.original_text)

    down = await run(processor, reply("Fine. Bad idea. Later."))
    assert spoken(down) == ["Fine.", FALLBACK]
    assert checked == ["Fine.", "Bad idea."]
    assert isinstance(down[-1], LLMFullResponseEndFrame)


async def test_reply_after_a_block_is_checked_normally_with_a_judge():
    judge = FakeClassifier(judge=says_bad, delay=0.02)
    frames = reply("Bad. Dropped.") + reply("Hello again.")
    down = await run(OutputGuardProcessor(judged(judge)), frames)
    assert spoken(down) == [FALLBACK, "Hello again."]


async def test_frames_wait_for_earlier_checks():
    judge = FakeClassifier(delay=0.05)
    call = call_frame()
    frames = [LLMFullResponseStartFrame(), LLMTextFrame("Let me check. "), call]
    frames += [LLMTextFrame("Done."), LLMFullResponseEndFrame()]
    down = await run(OutputGuardProcessor(judged(judge)), frames)
    assert [type(f) for f in down] == [
        LLMFullResponseStartFrame,
        AggregatedTextFrame,
        FunctionCallInProgressFrame,
        AggregatedTextFrame,
        LLMFullResponseEndFrame,
    ]


async def test_interruption_cancels_pending_checks():
    judge = FakeClassifier(delay=0.2)
    call = call_frame()
    frames = [LLMFullResponseStartFrame(), LLMTextFrame("Slow one. "), call]
    frames += [SleepFrame(sleep=0.05), InterruptionFrame(), SleepFrame(sleep=0.05)]
    frames += reply("New reply.")
    processor = OutputGuardProcessor(judged(judge))
    start = time.perf_counter()
    down = await run(processor, frames)
    assert spoken(down) == ["New reply."]
    assert call in down  # uninterruptible, so it survives
    assert time.perf_counter() - start < 1.0


async def test_unspoken_text_is_checked_in_order_with_a_judge():
    judge = FakeClassifier(judge=says_bad, delay=0.02)
    frames = [*reply("Hello."), unspoken("Bad note."), unspoken("Good note.")]
    down = await run(OutputGuardProcessor(judged(judge)), frames)
    texts = [f.text for f in down if isinstance(f, TextFrame)]
    assert texts == ["Hello.", "Good note."]


async def test_judge_failure_blocks_with_fallback():
    judge = FakeClassifier(error=RuntimeError("down"))
    down = await run(OutputGuardProcessor(judged(judge)), reply("Hello. There."))
    assert spoken(down) == [FALLBACK]


async def test_text_after_a_block_is_not_checked():
    judge = FakeClassifier(judge=says_bad)
    # "Bad one." is complete as soon as "Mo" arrives, so it is blocked during the pause.
    frames = [LLMFullResponseStartFrame(), LLMTextFrame("Bad one. Mo"), SleepFrame(sleep=0.05)]
    frames += [LLMTextFrame("re text. "), LLMTextFrame("And more."), LLMFullResponseEndFrame()]
    down = await run(OutputGuardProcessor(judged(judge)), frames)
    assert spoken(down) == [FALLBACK]
    assert [state for state, _ in judge.calls] == ["Bad one."]


async def test_full_reply_checks_unspoken_text():
    frames = [unspoken("Try Acme Corp."), unspoken("Mail a@b.com"), unspoken("Fine.")]
    down = await run(OutputGuardProcessor(make_guard(), strategy="full_reply"), frames)
    assert [f.text for f in down if type(f) is TextFrame] == ["Mail [email]", "Fine."]


def broken_fallback(verdict: Verdict) -> str:
    raise RuntimeError("bug in the fallback function")


@pytest.mark.parametrize("strategy", ["sentence", "full_reply"])
async def test_crashing_check_fails_closed(strategy: Any):
    guard = Guard([BannedTerms(["acme corp"], id="no-competitors")], fallback=broken_fallback)
    frames = reply("Try Acme Corp.") + reply("Hello.")
    down = await run(OutputGuardProcessor(guard, strategy=strategy), frames)
    assert spoken(down) == ["Hello."]


async def test_crashing_check_can_fail_open():
    guard = Guard(
        [BannedTerms(["acme corp"], id="no-competitors")],
        fallback=broken_fallback,
        on_error="allow",
    )
    down = await run(OutputGuardProcessor(guard), reply("Try Acme Corp."))
    assert spoken(down) == ["Try Acme Corp."]


async def test_parallel_checks_are_capped_as_a_sliding_window():
    judge = FakeClassifier(delay=0.05)
    sentences = [f"Sentence {i}." for i in range(8)]
    processor = OutputGuardProcessor(judged(judge), max_parallel_checks=3)
    down = await run(processor, reply(" ".join(sentences)))
    assert spoken(down) == sentences
    assert judge.max_in_flight == 3
    assert [sentence_of(state) for state, _ in judge.calls] == sentences  # started in order


async def test_default_cap_is_five():
    judge = FakeClassifier(delay=0.05)
    sentences = [f"Sentence {i}." for i in range(8)]
    await run(OutputGuardProcessor(judged(judge)), reply(" ".join(sentences)))
    assert judge.max_in_flight == 5


async def test_one_check_at_a_time():
    judge = FakeClassifier(delay=0.01)
    await run(OutputGuardProcessor(judged(judge), max_parallel_checks=1), reply("A. B. C."))
    assert judge.max_in_flight == 1


async def test_block_cancels_waiting_checks_before_they_call_the_judge():
    judge = FakeClassifier(judge=says_bad, delay=0.05)
    sentences = ["Bad start."] + [f"Sentence {i}." for i in range(6)]
    processor = OutputGuardProcessor(judged(judge), max_parallel_checks=2)
    down = await run(processor, reply(" ".join(sentences)))
    assert spoken(down) == [FALLBACK]
    assert len(judge.calls) == 2  # only the first window was ever sent


def test_invalid_max_parallel_checks():
    with pytest.raises(ValueError, match="max_parallel_checks"):
        OutputGuardProcessor(make_guard(), max_parallel_checks=0)


# --- the conversation and the reply so far ----------------------------------------------


async def test_judge_sees_the_conversation():
    context = LLMContext(
        [
            {"role": "system", "content": "You are Mitra."},
            {"role": "user", "content": "Can I stop my tablets?"},
        ]
    )
    judge = FakeClassifier()
    await run(OutputGuardProcessor(judged(judge), llm_context=context), reply("Yes, go ahead."))
    assert judge.calls[0][0] == {
        "conversation": [{"role": "user", "content": "Can I stop my tablets?"}],
        "reply": "Yes, go ahead.",
    }


async def test_tool_and_service_specific_messages_are_left_out():
    context = LLMContext()
    context.add_message({"role": "user", "content": "When is my refill?"})
    context.add_message({"role": "tool", "content": "{}", "tool_call_id": "1"})
    context.add_message(LLMSpecificMessage(llm="x", message={"role": "user", "content": "raw"}))
    judge = FakeClassifier()
    await run(OutputGuardProcessor(judged(judge), llm_context=context), reply("On Monday."))
    assert judge.calls[0][0]["conversation"] == [{"role": "user", "content": "When is my refill?"}]


async def test_conversation_is_read_again_for_each_reply():
    context = LLMContext([{"role": "user", "content": "first"}])
    judge = FakeClassifier()
    processor = OutputGuardProcessor(judged(judge), llm_context=context)

    @processor.event_handler("on_check")
    async def on_check(proc: OutputGuardProcessor, verdict: Verdict) -> None:  # pyright: ignore[reportUnusedFunction]
        if verdict.original_text == "One.":
            context.add_message({"role": "user", "content": "second"})

    await run(processor, [*reply("One."), SleepFrame(sleep=0.1), *reply("Two.")])
    seen = [[m["content"] for m in state["conversation"]] for state, _ in judge.calls]
    assert seen == [["first"], ["first", "second"]]


async def test_conversation_stays_the_same_within_a_reply():
    # Pipecat may add the reply to the context while it is spoken; it must not count twice.
    context = LLMContext([{"role": "user", "content": "question"}])
    judge = FakeClassifier()
    processor = OutputGuardProcessor(judged(judge), llm_context=context, max_parallel_checks=1)

    @processor.event_handler("on_check")
    async def on_check(proc: OutputGuardProcessor, verdict: Verdict) -> None:  # pyright: ignore[reportUnusedFunction]
        context.add_message({"role": "assistant", "content": verdict.original_text})

    frames = [LLMFullResponseStartFrame(), LLMTextFrame("One. "), LLMTextFrame("Two. ")]
    frames += [SleepFrame(sleep=0.1), LLMTextFrame("Three."), LLMFullResponseEndFrame()]
    await run(processor, frames)
    assert [len(state["conversation"]) for state, _ in judge.calls] == [1, 1, 1]


async def test_each_sentence_is_judged_with_the_ones_before_it():
    judge = FakeClassifier()
    frames = reply("Your sugar is fine. So you can drop it. Bye.") + reply("Hello.")
    await run(OutputGuardProcessor(judged(judge)), frames)
    assert [state for state, _ in judge.calls] == [
        "Your sugar is fine.",
        {"reply_so_far": "Your sugar is fine.", "reply": "So you can drop it."},
        {"reply_so_far": "Your sugar is fine. So you can drop it.", "reply": "Bye."},
        "Hello.",  # a new reply starts clean
    ]


async def test_interruption_clears_the_reply_so_far():
    judge = FakeClassifier()
    frames = [LLMFullResponseStartFrame(), LLMTextFrame("Old one. And"), SleepFrame(sleep=0.05)]
    frames += [InterruptionFrame(), SleepFrame(sleep=0.05), *reply("New one.")]
    await run(OutputGuardProcessor(judged(judge)), frames)
    assert [state for state, _ in judge.calls] == ["Old one.", "New one."]


async def test_full_reply_sees_the_conversation():
    context = LLMContext([{"role": "user", "content": "Can I stop?"}])
    judge = FakeClassifier()
    processor = OutputGuardProcessor(judged(judge), strategy="full_reply", llm_context=context)
    await run(processor, reply("Yes. Go ahead."))
    assert [state for state, _ in judge.calls] == [
        {"conversation": [{"role": "user", "content": "Can I stop?"}], "reply": "Yes. Go ahead."}
    ]


async def test_llm_context_keeps_the_other_context_fields():
    seen: list[CheckContext] = []

    @rule(id="spy")
    def spy(text: str, context: CheckContext) -> bool:
        seen.append(context)
        return False

    processor = OutputGuardProcessor(
        Guard([spy]),
        context=CheckContext(language="hi", metadata={"call": 7}),
        llm_context=LLMContext([{"role": "user", "content": "hi"}]),
    )
    await run(processor, reply("Namaste."))
    assert seen[0].language == "hi"
    assert seen[0].metadata == {"call": 7}
    assert len(seen[0].history) == 1


def test_history_from_two_places_is_an_error():
    context = CheckContext(history=[{"role": "user", "content": "hi"}])
    with pytest.raises(ValueError, match="not both"):
        OutputGuardProcessor(make_guard(), context=context, llm_context=LLMContext())


# --- on_check_error ---------------------------------------------------------------------


def errors_of(processor: OutputGuardProcessor) -> list[Verdict]:
    """Collect the verdicts passed to ``on_check_error``."""
    failed: list[Verdict] = []

    @processor.event_handler("on_check_error")
    async def on_check_error(proc: OutputGuardProcessor, verdict: Verdict) -> None:  # pyright: ignore[reportUnusedFunction]
        failed.append(verdict)

    return failed


@pytest.mark.parametrize(("on_error", "said"), [("block", FALLBACK), ("allow", "Hello.")])
async def test_failed_check_fires_on_check_error(on_error: Any, said: str):
    guard = judged(FakeClassifier(error=RuntimeError("rate limit")), on_error=on_error)
    processor = OutputGuardProcessor(guard)
    failed = errors_of(processor)
    down = await run(processor, reply("Hello."))
    assert spoken(down) == [said]
    [verdict] = failed
    assert verdict.errors[0].layer == "judge"
    assert "rate limit" in verdict.errors[0].message


async def test_error_fires_when_the_judge_takes_over():
    guard = Guard(
        policies={"bad": "Is it bad?"},
        classifier=FakeClassifier(error=RuntimeError("down")),
        judge=FakeClassifier(),
    )
    processor = OutputGuardProcessor(guard)
    failed = errors_of(processor)
    assert spoken(await run(processor, reply("Hello."))) == ["Hello."]
    assert failed[0].errors[0].escalated


async def test_no_error_event_when_checks_work():
    processor = OutputGuardProcessor(judged(FakeClassifier(judge=says_bad)))
    failed = errors_of(processor)
    await run(processor, reply("Bad."))
    assert failed == []


# --- connecting early -------------------------------------------------------------------


async def test_classifier_and_judge_are_set_up_but_not_closed():
    classifier, judge = FakeClassifier(), FakeClassifier()
    guard = Guard(policies={"bad": "Is it bad?"}, classifier=classifier, judge=judge)
    await run(OutputGuardProcessor(guard), [])
    assert (classifier.setups, judge.setups) == (1, 1)
    assert (classifier.cleanups, judge.cleanups) == (0, 0)  # the guard may be shared


async def test_classifier_used_for_both_layers_is_set_up_once():
    both = FakeClassifier()
    guard = Guard(policies={"bad": "Is it bad?"}, classifier=both, judge=both)
    await run(OutputGuardProcessor(guard), [])
    assert both.setups == 1


async def test_failed_setup_does_not_stop_the_call():
    judge = FakeClassifier(setup_error=RuntimeError("unreachable"))
    assert spoken(await run(OutputGuardProcessor(judged(judge)), reply("Hi."))) == ["Hi."]


async def test_slow_setup_does_not_hold_up_the_call():
    judge = FakeClassifier(setup_delay=30)
    start = time.perf_counter()
    guard = judged(judge, classifier_timeout=0.05)
    assert spoken(await run(OutputGuardProcessor(guard), reply("Hi."))) == ["Hi."]
    assert time.perf_counter() - start < 5
    assert judge.setups == 0  # cancelled when the pipeline ended


# --- metrics ----------------------------------------------------------------------------


async def metrics_of(
    processor: OutputGuardProcessor, frames: Sequence[Frame], *, enabled: bool = True
) -> list[list[ProcessingMetricsData]]:
    params = PipelineParams(enable_metrics=enabled)
    down, _ = await run_test(processor, frames_to_send=frames, pipeline_params=params)
    found = [
        [d for d in f.data if isinstance(d, ProcessingMetricsData)]
        for f in down
        if isinstance(f, MetricsFrame)
    ]
    # Pipecat first reports zeros for every processor.
    return [data for data in found if any(d.value for d in data)]


async def test_check_duration_is_reported_as_metrics():
    classifier, judge = FakeClassifier(default=0.5, delay=0.02), FakeClassifier(delay=0.03)
    guard = Guard(policies={"bad": "Is it bad?"}, classifier=classifier, judge=judge)
    processor = OutputGuardProcessor(guard)
    first, second = await metrics_of(processor, reply("One. Two."))
    assert [d.processor for d in first] == [processor.name, classifier.name, judge.name]
    total, classified, judged_ = (d.value for d in first)
    assert 0.04 < total < 1  # seconds
    assert total >= classified + judged_
    assert len(second) == 3


async def test_layers_that_did_not_run_are_not_reported():
    processor = OutputGuardProcessor(make_guard())
    [data] = await metrics_of(processor, reply("One."))
    assert [d.processor for d in data] == [processor.name]


async def test_no_metrics_unless_the_pipeline_enables_them():
    processor = OutputGuardProcessor(make_guard())
    assert await metrics_of(processor, reply("One."), enabled=False) == []


# --- check_tts_speak --------------------------------------------------------------------


def scripted(frames: Sequence[Frame]) -> list[str]:
    return [f.text for f in frames if isinstance(f, TTSSpeakFrame)]


@pytest.mark.parametrize("strategy", ["sentence", "full_reply"])
async def test_tts_speak_frames_are_checked_when_asked(strategy: Any):
    private = TTSSpeakFrame("Mail a@b.com.", append_to_context=False)
    fine = TTSSpeakFrame("Welcome!")
    blank = TTSSpeakFrame(" ")
    frames = [fine, private, TTSSpeakFrame("Try Acme Corp."), blank]
    processor = OutputGuardProcessor(make_guard(), strategy=strategy, check_tts_speak=True)
    down = await run(processor, frames)
    assert scripted(down) == ["Welcome!", "Mail [email].", FALLBACK, " "]
    speaks = [f for f in down if isinstance(f, TTSSpeakFrame)]
    assert speaks[0] is fine
    assert speaks[1].append_to_context is False
    assert private.text == "Mail a@b.com."  # the app's own frame is not changed


async def test_blocked_tts_speak_without_fallback_is_dropped():
    guard = Guard([BannedTerms(["acme corp"], id="no-competitors")])
    processor = OutputGuardProcessor(guard, check_tts_speak=True)
    assert scripted(await run(processor, [TTSSpeakFrame("Try Acme Corp.")])) == []


async def test_tts_speak_and_the_reply_do_not_affect_each_other():
    judge = FakeClassifier(judge=says_bad, delay=0.02)
    frames = [LLMFullResponseStartFrame(), LLMTextFrame("One. "), TTSSpeakFrame("Bad line.")]
    frames += [
        LLMTextFrame("Two. Bad. Three. "),
        TTSSpeakFrame("Good line."),
        LLMTextFrame("Four."),
    ]
    processor = OutputGuardProcessor(judged(judge), check_tts_speak=True)
    down = await run(processor, [*frames, LLMFullResponseEndFrame()])
    said = [f.text for f in down if isinstance(f, (AggregatedTextFrame, TTSSpeakFrame))]
    assert said == ["One.", FALLBACK, "Two.", FALLBACK, "Good line."]
    states = [state for state, _ in judge.calls]
    assert "Bad line." in states  # judged alone, not as part of the reply
    assert {"reply_so_far": "One.", "reply": "Two."} in states


async def test_interruption_drops_tts_speak_unless_it_is_uninterruptible():
    judge = FakeClassifier(judge=says_bad, delay=0.2)
    keep, keep_bad = TTSSpeakFrame("Keep me."), TTSSpeakFrame("Bad but kept.")
    keep.interruptible = keep_bad.interruptible = False
    frames: list[Frame] = [TTSSpeakFrame("Drop me."), keep, keep_bad, SleepFrame(sleep=0.05)]
    frames += [InterruptionFrame()]
    processor = OutputGuardProcessor(judged(judge), check_tts_speak=True)
    down = await run(processor, frames)
    assert scripted(down) == ["Keep me.", FALLBACK]  # kept, but still checked
    assert all(f.interruptible is False for f in down if isinstance(f, TTSSpeakFrame))


async def test_tts_speak_sees_the_latest_conversation():
    context = LLMContext([{"role": "user", "content": "first"}])
    judge = FakeClassifier()
    processor = OutputGuardProcessor(judged(judge), llm_context=context, check_tts_speak=True)

    @processor.event_handler("on_check")
    async def on_check(proc: OutputGuardProcessor, verdict: Verdict) -> None:  # pyright: ignore[reportUnusedFunction]
        if verdict.original_text == "One.":
            context.add_message({"role": "user", "content": "second"})

    await run(processor, [TTSSpeakFrame("One."), SleepFrame(sleep=0.1), TTSSpeakFrame("Two.")])
    assert [len(state["conversation"]) for state, _ in judge.calls] == [1, 2]
