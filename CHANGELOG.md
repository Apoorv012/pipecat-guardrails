# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.4.0] - 2026-12-14

The first beta. The classifier and judge can now see the conversation, and the processor reports
failed checks and timings.

**Upgrading:** nothing in your code has to change. With policies and the default `sentence`
strategy, the classifier and judge now also get the earlier sentences of the reply, so expect
slightly more tokens per check. Pass `llm_context=` to add the conversation.

### Added
- `OutputGuardProcessor(guard, llm_context=context)`: the classifier and judge see the recent
  conversation in a pipeline, so "Yes, that's fine." can be judged by the question it answers.
  Only user and assistant text is used, not system prompts or tool messages.
- With `strategy="sentence"`, the classifier and judge see the earlier sentences of the same
  reply, and are told to judge only the new one. `CheckContext.reply_so_far` does the same when
  you call `guard.check()` yourself.
- `on_check_error` event on `OutputGuardProcessor`: a rule, the classifier or the judge failed
  or timed out, even if the text was let through. (Pipecat already uses `on_error` for pipeline
  errors.)
- `OutputGuardProcessor(guard, check_tts_speak=True)` also checks `TTSSpeakFrame`s, the lines
  your own code speaks. A blocked line is replaced by the fallback. Off by default.
- With metrics enabled in the pipeline, each check's duration is sent as a `MetricsFrame`: the
  total, and the classifier's and judge's share.
- `examples/eval/context.jsonl`, 22 replies that need context to judge, and a `reply_so_far`
  field in eval datasets. With context, recall went from 0.50 to 1.00 for Jev and from 0.25 to
  1.00 for the LLM judge ([results](docs/eval/README.md#replies-that-need-context)).

### Changed
- Redacting rules now also apply to `CheckContext.history` before it is sent to the classifier
  or judge. Before, only the reply was redacted.
- Only the text of history messages is sent. Images, audio and messages without text are left
  out and don't count towards `history_turns`.
- When earlier text is sent, each policy question starts with a note to judge only the reply.
- `OutputGuardProcessor` sets up the classifier and judge when the pipeline starts. Jev's
  connection is then open before the first sentence, which made the first check about 75 ms
  faster (383 to 309 ms, median of 6). It waits at most `classifier_timeout` for this.
- `examples/health_bot.py` passes its conversation to the guard.
- In the examples, a model alone now decides medical advice. The `no-med-advice:terms` word
  list is used only in rules-only setups: it blocked safe replies such as "don't stop taking it
  without asking your doctor" before the model saw them. On the sample, F1 went from 0.96 to
  1.00 with Jev, with nothing new missed ([results](docs/eval/README.md)).
- Tested with Pipecat 1.18.0.
- In CI, the end-to-end evals run weekly (or by hand) instead of every night, because each run
  makes paid API calls. The nightly tests and type check are unchanged.

## [0.3.2] - 2026-12-14

### Added
- End-to-end evals in `evals/`, run with Pipecat's eval harness
  (`pipecat eval suite evals/manifest.yaml`). They start `examples/echo_bot.py` and check the
  text its TTS actually speaks: allowed, redacted, blocked by a rule, blocked by the Hinglish
  word list, and a paraphrase only the Jev classifier catches. A new `evals` dependency group
  installs what they need.
- `examples/echo_bot.py` and `examples/health_bot.py` accept connections from `pipecat eval`.
- A nightly CI job that runs the tests and the type check against Pipecat's latest release and
  its `main` branch, and the evals against `main` when the API keys are set as secrets.

- `.env.example`, listing every key the examples and evals use.

### Changed
- `examples/health_bot.py` and the judge in `examples/eval/guards.py` use any OpenAI-compatible
  LLM instead of Sarvam's: set `OPENAI_API_KEY`, `OPENAI_MODEL` and, for a provider other than
  OpenAI, `OPENAI_BASE_URL`. Sarvam's LLM still works through its OpenAI-compatible endpoint.
- The voice examples build their speech services in one function, `make_speech()`, so another
  STT or TTS is a two-line change. They still use Sarvam's.
- Tested with Pipecat 1.16.0 (`uv.lock`). The README says so, as Pipecat asks of community
  integrations.
- The test doubles accept the third argument of `BaseClassifier._ask` under either name
  (`images` up to Pipecat 1.15, `inputs` after), so the tests pass on 1.16 and on `main`.
  The library itself only uses the public `yes_no()` and needed no change.
- The package's homepage is now its page in the Pipecat docs, also linked from the README.

## [0.3.1] - 2026-11-16

Examples you can talk to, and the rest of the milestone 3 eval.

### Added
- `examples/echo_bot.py`: a voice bot that repeats what you say through the guard (rules and
  the Jev classifier), so you control what it tries to say. `--rules-only` and `--shadow`.
- `examples/health_bot.py`: a medicine-reminder voice bot with a refill tool and all three
  layers (rules, Jev, a Sarvam LLM judge), a fallback line per rule, and `--naughty`,
  `--rules-only`, `--shadow` and `--strategy` options.
- Both use Sarvam for speech-to-text, the LLM and text-to-speech, and a browser client over
  WebRTC (no PyAudio). Their dependencies are in a new `examples` dependency group.
- The eval's example guards use Sarvam's LLM as the judge when `SARVAM_API_KEY` is set.
  `docs/eval/` now has all four rows: rules only 0.70 F1, + Jev 0.96, + Sarvam judge 0.94,
  all three 0.96.

### Removed
- `examples/pipecat_bot.py` (Deepgram, Cartesia and OpenAI over local audio). It needed
  PyAudio, which has no Python 3.14 wheel on Windows; the two browser bots replace it.

## [0.3.0] - 2026-11-02

Policies, answered by a classifier and an LLM judge, and an eval command to measure them.

### Added
- Policies: rules written as yes/no questions (`Guard(policies={"id": "Does this reply ...?"})`,
  or `Policy(...)` with examples of what counts as yes and no, thresholds, an action and an
  error policy). They catch what word lists miss: paraphrases, Hinglish, and safe sentences
  that happen to contain a banned word.
- The rules → classifier → judge cascade. `classifier=` (layer 2, e.g. TypeSafe Jev) answers
  every policy in one call and decides when it is sure; `judge=` (layer 3, any LLM through
  Pipecat's `LLMClassifier`) decides the rest. Either one can be used alone. Both take any
  Pipecat classifier.
- The classifier and judge see the redacted text, plus the last few turns of
  `CheckContext.history` (`history_turns=4`). Per-layer timeouts (`classifier_timeout=2.0`,
  `judge_timeout=5.0`); failures follow `on_error`, and a classifier failure goes to the judge.
- `OutputGuardProcessor` checks sentences concurrently and still releases them in order, so
  usually only the first sentence of a reply waits for a classifier or judge round trip.
  `max_parallel_checks` (default 5) caps how many run at once, as a sliding window: a
  sentence holds its slot until it is released, so after a block the checks still waiting
  are cancelled before they call the classifier or judge.
- `pipecat-guardrails eval data.jsonl --guard module:name`: precision, recall and F1 per label,
  latency per check and per layer, error rate, and the list of mistakes. Compare several
  guards at once, `--repeat`, `--json`, and `--diff` against a saved report to catch
  regressions in CI.
- A sample dataset and four guards (rules only, rules + Jev, rules + LLM judge, all three) in
  `examples/eval/`.
- Results on the sample in `docs/eval/`: adding the Jev classifier to the rules raised F1 from
  0.70 to 0.96 (recall 0.58 → 1.00) at about 310 ms per check.
- `Violation.layer` and `CheckError.layer` say which layer decided or failed;
  `CheckError.escalated` marks a classifier failure that went on to the judge.
- `Guard.enable()` / `Guard.disable()` also take policy ids; new `Guard.policies` and
  `Guard.policy()`.

### Changed
- `on_check` and `on_violation` fire when a sentence is released, in sentence order. A
  sentence dropped because an earlier one was blocked no longer fires them.
- If a check itself crashes (for example, a fallback function that raises), the processor
  now follows the guard's `on_error` instead of stopping.

## [0.2.1] - 2026-11-01

### Fixed
- `strategy="full_reply"`: a user interruption while a reply was held also threw away the
  function-call frames held with it. Pipecat marks those frames uninterruptible, and losing them
  left the function call out of the conversation history. They are now passed on.
- A plain `TextFrame` with `skip_tts=True` passed through unchecked. It is not spoken but can
  still reach the conversation history and the client app, so it is now checked: dropped if
  blocked, redacted if a rule redacts.

## [0.2.0] - 2026-10-31

The Pipecat processor: put one line between the LLM and the TTS.

### Added
- `OutputGuardProcessor`: a Pipecat processor that sits between the LLM and the TTS and checks
  each sentence before it is spoken. Allowed sentences pass, redacted ones are spoken with the
  matches replaced, and a block drops the rest of the reply and speaks the guard's fallback.
  Blocked text never reaches the TTS, so it never enters the conversation history.
- `strategy="full_reply"`: hold the whole reply, check it once, then speak it.
- Handles user interruptions, keeps non-text frames (function calls, scripted `TTSSpeakFrame`s)
  in order, checks `LLMTextProcessor` output as units, and skips expressive sound/pause units.
- `on_violation` and `on_check` events.
- `guarded_rtvi_observer_params()`: RTVI settings that stop raw, unchecked LLM text from being
  sent to client apps.
- Examples: `examples/pipeline_demo.py` (runs offline, no API keys) and `examples/pipecat_bot.py`
  (a full voice bot).

## [0.1.0] - 2026-10-31

First usable release: the rule layer and `Guard.check()`. The Pipecat processor and the
classifier / LLM-judge layers come in later releases.

### Added
- `Guard.check()`: checks text against the configured rules and returns a `Verdict` with the
  action (allow, flag, redact, block), the text to speak, violations, errors and per-rule latency.
- Rules (all opt-in): `BannedTerms` (whole-word, case- and Unicode-insensitive, works for
  Devanagari, with word variants), `Regex`, `PII`, and `@rule` for custom functions.
- PII recognizers: email, phone, card (Luhn), IP address, and custom regexes.
- India pack: Aadhaar (Verhoeff checksum), PAN, UPI id and Indian phone recognizers, plus
  `hinglish_word_pattern` for Hinglish spelling variants.
- Shadow mode, fail-open/fail-closed error policy, `enabled` flag and `Guard.enable()` /
  `Guard.disable()`, and an `on_decision` hook.
- Matching treats curly quotes and en/em dashes as ASCII, so `"don't worry"` also matches
  the curly-apostrophe form LLMs often write.
- Examples: the same health bot in English and Hinglish (`examples/whole_reply_*.py`).
- `SentenceChunker`: a streaming sentence splitter that handles decimals, abbreviations
  (including Indian ones like `Tab.` and `Smt.`), ellipses and Devanagari danda.

## [0.0.1] - 2026-10-31

### Added
- Package structure, CI and release workflow. No guardrail functionality yet.

[Unreleased]: https://github.com/Apoorv012/pipecat-guardrails/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/Apoorv012/pipecat-guardrails/compare/v0.3.2...v0.4.0
[0.3.2]: https://github.com/Apoorv012/pipecat-guardrails/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/Apoorv012/pipecat-guardrails/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/Apoorv012/pipecat-guardrails/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/Apoorv012/pipecat-guardrails/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/Apoorv012/pipecat-guardrails/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Apoorv012/pipecat-guardrails/compare/v0.0.1...v0.1.0
[0.0.1]: https://github.com/Apoorv012/pipecat-guardrails/releases/tag/v0.0.1
