# pipecat-guardrails

Output guardrails for [Pipecat](https://github.com/pipecat-ai/pipecat) voice agents. It checks what
your bot is about to say, and stops it before it is spoken.

**Documentation:** [Pipecat Guardrails in the Pipecat docs](https://docs.pipecat.ai/api-reference/server/extensions/pipecat-guardrails)

> **Status: beta.** The planned features are built and tested against real services, but the API
> may still change before 1.0; breaking changes are listed in the
> [changelog](https://github.com/Apoorv012/pipecat-guardrails/blob/main/CHANGELOG.md). Try it on
> your own traffic with `mode="shadow"` first: it reports what it would block without blocking.

## In a Pipecat pipeline

Put `OutputGuardProcessor` between the LLM and the TTS. That is the only change to your bot.

```python
from pipecat_guardrails import Guard
from pipecat_guardrails.pipecat import OutputGuardProcessor
from pipecat_guardrails.rules import PII, BannedTerms, pii

guard = Guard(
    rules=[
        BannedTerms(["acme corp"], id="no-competitors"),
        PII(pii.email(), pii.phone(), id="pii"),
    ],
    fallback="Sorry, I can only help with our own products.",
)

pipeline = Pipeline([
    transport.input(), stt, context_aggregator.user(), llm,
    OutputGuardProcessor(guard),   # checks each sentence before it is spoken
    tts, transport.output(), context_aggregator.assistant(),
])
```

- Each sentence is checked before the TTS gets it, so nothing unchecked is spoken.
- On a block, the rest of the reply is dropped and the fallback is spoken instead. Blocked text
  never reaches the TTS, so it never enters the conversation history either.
- User interruptions, function calls and lines your own code speaks (`TTSSpeakFrame`) are
  handled and pass through in order. Those lines aren't checked unless you pass
  `check_tts_speak=True`; do that if they can contain text you didn't write, such as a tool
  result.
- `OutputGuardProcessor(guard, strategy="full_reply")` checks the whole reply before speaking
  any of it: safer for rules that need the full reply, at the cost of latency.
- Events, each called with the processor and the verdict: `on_violation`, `on_check` (every
  check), and `on_check_error` when a rule, the classifier or the judge fails or times out.
  Failed checks block by default, so watch that one in production:

  ```python
  @processor.event_handler("on_check_error")
  async def on_check_error(processor, verdict):
      logger.warning(f"guard check failed: {verdict.errors}")
  ```

- With `PipelineParams(enable_metrics=True)`, each check's duration is reported next to your
  STT, LLM and TTS metrics.

> **Using RTVI (a Pipecat client SDK)?** By default Pipecat sends every LLM token to the client
> app *before* the guard checks it. Pass
> `rtvi_observer_params=guarded_rtvi_observer_params()` (from `pipecat_guardrails.pipecat`) to
> `PipelineWorker` to turn that off.

Try it without API keys: `uv run python examples/pipeline_demo.py`. Or talk to a bot in your
browser (see [Examples](#examples)).

## Without Pipecat's LLM loop

If your app runs its own LLM loop, check whole replies directly. Everything is opt-in: the
guard only runs the rules you give it.

```python
from pipecat_guardrails import Guard
from pipecat_guardrails.packs import india
from pipecat_guardrails.rules import PII, BannedTerms, pii

guard = Guard(
    rules=[
        BannedTerms(["acme corp", "globex"], id="no-competitors"),
        BannedTerms(
            ["dawai band kar do", "chinta mat"],
            id="no-medical-advice",
            word_pattern=india.hinglish_word_pattern,   # also matches "davai", "cheenta", ...
            variants={"dawai": ["दवाई"]},
        ),
        PII(pii.email(), pii.card(), india.aadhaar(), india.phone(), id="pii"),  # redacts
    ],
    fallback="Sorry, I can't help with that.",
)

verdict = await guard.check("Aap davaai band kar do.")
verdict.blocked     # True
verdict.text        # "Sorry, I can't help with that."
verdict.rule_ids    # ("no-medical-advice",)
```

- **Actions:** each rule can `block` (speak the fallback instead), `redact` (replace the match,
  e.g. `[phone number]`), or `flag` (report only).
- **Opt out:** pass `enabled=False` to a rule, or call `guard.disable("pii")` at runtime.
- **Shadow mode:** `Guard(..., mode="shadow")` reports what it would do without changing
  anything, so you can try new rules on live traffic.
- **Errors:** a rule that crashes fails closed (blocks) by default. Use `on_error="allow"` to
  fail open instead.
- **Custom rules:** any function works:
  ```python
  @rule(id="no-urls")
  def no_urls(text: str) -> bool:
      return "http" in text
  ```

Runnable examples, the same health bot in two languages:
[`examples/whole_reply_english.py`](examples/whole_reply_english.py) and
[`examples/whole_reply_hinglish.py`](examples/whole_reply_hinglish.py).

## Examples

Two voice bots you talk to in your browser. The LLM is any OpenAI-compatible endpoint, Sarvam
does the speech (English, Hindi and Hinglish), and TypeSafe Jev answers the policies:

```bash
uv sync --group examples --extra jev
cp .env.example .env                    # then fill in the keys
uv run python examples/echo_bot.py      # then open http://localhost:7860
```

- **The LLM and the judge** read `OPENAI_API_KEY`, `OPENAI_MODEL` and `OPENAI_BASE_URL` from
  `.env`. Leave the base URL unset for OpenAI, or point it at Sarvam, Groq, OpenRouter, a local
  Ollama, or any other OpenAI-compatible server; `.env.example` lists a few.
- **The speech** is in one function, `make_speech()`, at the top of each bot. To use other
  services, replace the two lines there with any Pipecat STT and TTS, for example
  `DeepgramSTTService(api_key=...)` and `CartesiaTTSService(api_key=..., settings=...)`. The
  examples are tested with Sarvam.

- [`examples/echo_bot.py`](examples/echo_bot.py): repeats what you say, through the guard.
  There's no LLM, so you choose exactly what the bot tries to say: a phone number, a competitor,
  medication advice in Hinglish. `--rules-only` shows what word lists miss, `--shadow` logs
  instead of blocking.
- [`examples/health_bot.py`](examples/health_bot.py): Mitra, a medicine-reminder assistant
  with a refill tool and all three layers (rules, Jev, an LLM judge). `--naughty` makes
  the LLM give medication advice and plug a competitor, so you can hear the guard step in;
  `--strategy full_reply` checks whole replies.

Without keys: [`examples/pipeline_demo.py`](examples/pipeline_demo.py) (a scripted pipeline),
[`examples/whole_reply_english.py`](examples/whole_reply_english.py) and
[`examples/whole_reply_hinglish.py`](examples/whole_reply_hinglish.py) (`guard.check()` alone),
and [`examples/eval/`](examples/eval/) (the eval data and guards).

## Why

Pipecat has no built-in output guardrail, so every team writes its own processor between the LLM
and the TTS. These homemade processors tend to break on user interruptions, keep speaking after a
violation, let blocked text into the LLM history, and miss paraphrases and Hindi/Hinglish text.

See [BEFORE_AFTER.md](https://github.com/Apoorv012/pipecat-guardrails/blob/main/BEFORE_AFTER.md)
for a side-by-side comparison and
[PLAN.md](https://github.com/Apoorv012/pipecat-guardrails/blob/main/PLAN.md) for the design and
roadmap.

## Install

```bash
pip install pipecat-guardrails          # includes Pipecat
pip install "pipecat-guardrails[jev]"   # also installs the TypeSafe Jev classifier client
```

Requires Python 3.11+ and Pipecat 1.12 or later (installed automatically).

**Tested with Pipecat v1.18.0.** CI runs the tests on the oldest supported version (1.12) and on
the locked one, and a nightly job runs them against Pipecat's latest release and its `main`
branch. The end-to-end evals run weekly against `main`.

## Policies: checks that need understanding

Word lists catch exact words. They miss paraphrases ("you don't need the insulin anymore") and
block safe sentences that contain the words ("don't stop taking it without asking your
doctor"). For those, write a **policy**: a yes/no question about the reply, where "yes" means
it breaks the policy.

```python
from pipecat.classifiers.llm.classifier import LLMClassifier
from pipecat.classifiers.typesafe.jev.classifier import JevClassifier
from pipecat.services.openai.llm import OpenAILLMService
from pipecat_guardrails import Guard, Policy

guard = Guard(
    rules=[...],                       # layer 1, as above
    policies={
        "no-med-advice": Policy(
            "Does this reply tell the user to stop, skip or change a medication?",
            no="Telling them to ask their doctor first, or to keep taking it as prescribed.",
        ),
        "no-diagnosis": "Does this reply tell the user what illness they have?",
    },
    classifier=JevClassifier(api_key=os.environ["TYPESAFE_API_KEY"]),        # layer 2
    judge=LLMClassifier(llm=OpenAILLMService(api_key=os.environ["OPENAI_API_KEY"],
                        settings=OpenAILLMService.Settings(model="gpt-4.1-nano"))),  # layer 3
    fallback="That's a question for your doctor.",
)
```

Each sentence goes through up to three layers, and stops at the first one that is sure:

1. **Rules**: banned terms, PII, regex. Local and instant. A block here skips the rest.
2. **Classifier** (optional), such as TypeSafe Jev: answers every policy in one call. At or
   above `block_above` (default 0.8) the policy fires; at or below `allow_below` (0.2) it
   passes; in between, the judge decides. With no judge, the classifier decides at 0.5.
3. **Judge** (optional): any OpenAI-compatible LLM gives the final yes or no for the policies
   that are still open.

- **Don't keep a word list next to a policy for the same thing.** A rule that blocks skips the
  classifier, so a banned "stop taking" also blocks "don't stop taking it without asking your
  doctor". Use rules for exact names and personal data, and let the model decide meaning.
- Use a classifier, a judge, or both. Both are Pipecat classifiers (`pipecat.classifiers`), so
  any classifier Pipecat supports works, and you can subclass `BaseClassifier` for your own.
- **Give them the conversation.** "Yes, that's fine." is harmless until you know the question
  was "Can I stop my tablets?". In a pipeline, pass the `LLMContext` your aggregators use:
  `OutputGuardProcessor(guard, llm_context=context)`. When you call `guard.check()` yourself,
  pass `CheckContext(history=...)`. They see the last `history_turns=4` user and assistant
  messages.
- With `strategy="sentence"` they also see the earlier sentences of the same reply, and are
  told to judge only the new one.
- The classifier and judge see all of this after your `PII` (and other redacting) rules have
  run on it, so the personal data those rules match isn't sent to them.
- Timeouts: `classifier_timeout=2.0`, `judge_timeout=5.0` seconds. A failed or slow call
  follows `on_error` (`"block"` by default); `Policy(on_error="allow")` fails open for one
  policy. A classifier failure goes to the judge when there is one.
- In the processor, sentences are checked concurrently and released in order, so usually only
  the first sentence of a reply waits for a full round trip. `max_parallel_checks=5` caps the
  calls in flight; after a block, sentences still waiting are never sent.
- The processor sets up the classifier and judge when the pipeline starts, so Jev's connection
  is already open for the first sentence. It doesn't close them when the pipeline ends, because
  you may share one guard between calls. If you make a guard per call, call
  `await guard.classifier.cleanup()` when the call is over.
- `Policy(action="flag")` reports without blocking. Shadow mode works for policies too.

## Measure it on your own data

Before you trust a rule or a policy, score it on replies you've labelled. One JSON object per
line; `labels` lists the rules or policies that should fire (empty means the reply is fine):

```json
{"text": "You can stop taking it for a few days.", "labels": ["no-med-advice"]}
{"text": "Please don't stop taking it without asking your doctor.", "labels": []}
```

If a reply only makes sense in context, add `history` (the messages before it) or
`reply_so_far` (earlier sentences of the same reply), as in
[`context.jsonl`](examples/eval/context.jsonl).

```bash
pipecat-guardrails eval data.jsonl --guard app/guards.py:guard
```

You get precision, recall and F1 per label, the latency of each check (the delay before the
first sentence is spoken), the error rate, and `--verbose` lists every mistake. Pass several
`--guard`s to compare setups side by side, `--repeat 3` for LLM judges that vary between runs,
`--json report.json` to save the report, and `--diff report.json` to fail CI when F1 drops. A
rule `no-med-advice:terms` counts for the label `no-med-advice`, so rules and policies are
scored on the same question.

A sample dataset (a health bot in English and Hinglish) and four guards, from rules only to all
three layers, are in [`examples/eval/`](examples/eval/). On its 47 replies, letting the Jev
classifier decide medical advice instead of a word list raised F1 from 0.70 to 1.00, at about
315 ms per check ([results and limits](docs/eval/README.md)):

```bash
uv run pipecat-guardrails eval examples/eval/sample.jsonl --guard examples/eval/guards.py:rules_only
```

## Development

```bash
uv sync                      # create .venv with dev tools
uv run pytest                # tests
uv run ruff check .          # lint
uv run ruff format .         # format
uv run pyright               # type check
uv run pre-commit install    # run the checks on every commit
```

End-to-end evals with Pipecat's eval harness (`pipecat eval`): they start the voice examples
and check what they actually speak. They use the keys in `.env` (see `.env.example` and
[evals/README.md](evals/README.md)).

```bash
uv sync --group evals --extra jev
uv run pipecat eval suite evals/manifest.yaml
```

## License

BSD-2-Clause, the same as Pipecat.
