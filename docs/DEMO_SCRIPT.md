# RecoverIQ — demo video script

**Target length: 2:45–3:00.** One command produces every frame of the demo, so
the whole thing is a single take with no editing required.

Everything below is deterministic: `python agent_demo.py` prints the same output
every time, so you can rehearse against the exact screen you'll record.

---

## Before you hit record

**Check these five things.** Each one is a claim the narration makes out loud.

1. `python agent_demo.py` runs clean and ends with `audit chain valid : True`.
2. The CI badge at the top of the GitHub README is **green**. If it is not, cut
   the words "CI green" from the closing line — do not say it on faith.
3. `python -m pytest -q` reports **93 passed**.
4. The repo on GitHub is public and the README renders (tables, mermaid diagram).
5. Your terminal shows the rupee-adjacent characters properly — the output uses
   `·` and `—`. **Windows Terminal** handles both; the old `cmd.exe` console does
   not always.

**Window setup**

| | |
|---|---|
| Terminal | Windows Terminal, **maximized**, font size 11–12 (the widest line is 221 chars, so a narrow window will wrap the email body awkwardly) |
| Browser | GitHub repo page, already scrolled to the top, other tabs closed |
| Order | Browser first, one Alt-Tab to the terminal at 0:48, never switch back |
| Terminal state | Run `cls` and pre-type the command **without pressing Enter**, so beat 3 starts instantly |

**Recording**: OBS or the Xbox Game Bar (`Win+G`) at 1080p. Record system audio
off, mic on. Speak at a normal pace — roughly 145 words a minute. The script is
written to that speed.

---

## The script

Timecodes are targets, not gospel. Word counts are given so you can tell
mid-take whether you're running long.

---

### BEAT 1 — the problem · 0:00–0:24 · 58 words

**Screen:** GitHub README, top of the page. Don't scroll yet.

> A payment fails. Most systems do one of two things — retry on a fixed
> schedule, or send everybody the same reminder. But a network error just needs
> a retry. An expired card will never go through, no matter how many times you
> try it. And someone who's out of money on the 28th usually has money on the
> 1st.

---

### BEAT 2 — what it is, and the number · 0:24–0:51 · 65 words

**Screen:** scroll slowly to the **Results** table. Land with the table filling
the screen and hold it there for the whole beat.

> RecoverIQ learns which of seven recovery actions each failed payment deserves.
> It's a contextual bandit — Thompson Sampling, with a shadow price on the
> budget so it paces spend instead of blowing it in the first hour. Five
> thousand failed payments, twenty-five thousand rupees. Always-retry recovers
> twenty-one percent. This recovers thirty-seven — and captures eighty percent
> of what an oracle that already knows the answers could do.

---

### BEAT 3 — run it · 0:51–1:11 · 47 words

**Action:** Alt-Tab to the terminal. Press Enter on the pre-typed command:

```
python agent_demo.py
```

It finishes in about two seconds. The banner is now on screen — **let it sit
there** for this whole beat, because the banner is exactly what you're saying.

> That core is done and tested. What's new is this layer — because deciding
> isn't acting. The old system picked an action and stopped. This one carries it
> out: checks it against the guardrails, works out when to fire it, writes the
> message, calls the tools, and logs every step.

---

### BEAT 4 — moment 1, the payday wait · 1:11–1:24 · 31 words

**Screen:** scroll down to `1. Payday-aware retry`. Put the `[SCHEDULE]` line in
the middle of the screen.

> Insufficient funds, day twenty-eight. Rather than burn a retry on an empty
> account, it waits sixty-three hours — to eleven in the morning on the first,
> once salary has landed.

---

### BEAT 5 — moment 2, the guardrail · 1:24–1:54 · 71 words

**This is the beat the video exists for. Slow down.**

**Screen:** scroll to `2. Guardrail refuses to act`. The `[GUARDRAIL] BLOCKED`
line should be dead centre. Pause for a full second before speaking.

> This is the one I'd actually look at. The model asks for human outreach on a
> risk-blocked payment. Reasonable call. But this customer is on the
> do-not-contact list — so the agent doesn't do it. It names the rule that
> stopped it, falls back to a retry, and the override goes into the audit trail.
> An agent you hand a budget to has to be able to say no.

---

### BEAT 6 — moments 3 and 5, timing · 1:54–2:09 · 36 words

**Screen:** scroll past `3. Quiet hours deferral`, keep going to
`5. Issuer downtime backoff`. One continuous scroll, don't stop in between.

> Same idea on timing. A nudge at seven in the morning gets deferred to ten, not
> dropped. And when the issuer is down, it backs off three hours instead of
> spending an attempt on a certain failure.

> **CUT THIS BEAT FIRST if you're running long.** It saves 15 seconds and costs
> the least — beats 5 and 7 are the ones that carry the submission.

---

### BEAT 7 — moment 4, the template registry · 2:09–2:28 · 48 words

**Screen:** scroll back up to `4. Message in the customer's language`. Frame the
`[COMPOSE]` block so the `RIQ-CARD-HI-SMS01` template id and the romanized body
are both visible.

> And the agent can't write its own text. Every message comes from a registered
> template with an ID — English, Hinglish, or Hindi in Latin script, because one
> Devanagari character turns a one-part SMS into three. Under India's DLT rules
> you can't invent transactional content at send time anyway, and it means a
> wrong amount is structurally impossible.

---

### BEAT 8 — summary, the honest caveat, close · 2:28–2:58 · 71 words

**Screen:** scroll to the bottom, to the `[4/4] Shift summary` block. Stay there
to the end.

> Four hundred payments the model had never seen. Five hundred tool calls,
> twenty-nine guardrail overrides, audit chain verified. Every adapter is
> simulated — no LLM, no network — so it reruns identically. And to be straight
> about it: this shows behaviour, not uplift. There's no real customer here, so
> I'm not claiming the timing rules lift recovery by any number. That needs a
> live test. Ninety-three tests, CI green. Repo's in the description.

**End on the terminal. No outro card, no music, no thanks-for-watching.**

---

## Things not to say

The submission is stronger for being precise. These are the specific ways this
demo could overclaim:

- **Do not attach a number to the agent layer.** The 37% and the ₹1.45M belong
  to the *evaluation* of the bandit. The agent's shift is a behaviour
  demonstration on a held-out stream — the synthetic environment has no notion
  of payday, so it literally cannot measure whether payday-aware timing helps.
  Beat 8 says this out loud on purpose; don't soften it.
- **Do not call the timing logic a model.** It's a set of hand-set rules. Saying
  "learned" would be false, and it's a five-second question to get caught on.
- **Do not imply anything is wired to a live provider.** Say "simulated" at
  least once — beat 8 does.
- **Do not say "agentic AI" as though an LLM is in the loop.** Nothing calls an
  LLM. The tool specs are published in function-calling shape so a planner
  *could* sit on top; that's a design property, not a feature you shipped.
- **Do not say the templates are in Hindi, full stop.** They are `hi-Latn` —
  Hindi romanized into Latin script. There is no Devanagari anywhere in the
  repo, and anyone who reads Hindi will spot that in two seconds. Beat 7 says
  "Hindi in Latin script" and gives the encoding reason, which turns a
  potential gotcha into a point in your favour.
- **Do not cite Razorpay's internals or RBI/TRAI rule numbers.** "India's DLT
  rules" is as specific as beat 7 gets, deliberately.

---

## If a take goes wrong

The output is byte-identical every run, so a fluffed line costs you one `cls`
and one Enter, not a re-shoot of the setup. Restart from the top of the beat
you're in — the terminal doesn't need resetting unless you want the banner back
on screen, in which case `cls` and re-run.

Common stumbles, all recoverable:

- **Scrolled past a moment.** Keep talking and scroll back; a small correction on
  camera reads as live, not sloppy.
- **Ran long.** Cut beat 6.
- **Terminal wrapped the email body into a wall of text.** Increase the window
  width or drop the font a point and re-run.

---

## If they ask a follow-up question

`docs/INTERVIEW_PREP.md` now has an **"The agent layer"** section with prepared
answers to the eight questions this demo invites, including the three awkward
ones: *"how much did the agent layer improve recovery"* (no number, and why),
*"your Hindi templates aren't in Hindi"* (they're `hi-Latn`, and the GSM-7
reason), and *"is there an LLM in the loop"* (no — the tool specs are
function-calling shaped, which is a design property, not a shipped feature).
Worth reading once before you record so the video and the doc agree.

---

## Plan B: read from the rendered report instead

If terminal scrolling is fighting you, the same five moments are written to
`results/agent_trace.md` with headings. Open it in VS Code and hit
`Ctrl+Shift+V` for the rendered preview — you get proper headings you can jump
between, and the code blocks stay intact.

Trade-off: it looks like a document rather than a live run. If you go this way,
still run `python agent_demo.py` on camera first so the reviewer sees the thing
execute, then switch. Everything else in the script is unchanged.

---

## What to put in the video description

```
RecoverIQ — failed-payment recovery as a contextual bandit, plus an
agentic execution layer that carries the decisions out.

Repo: https://github.com/Shivamparashar06/recoveriq

Everything in this video is reproducible with one command:
    python agent_demo.py

All adapters are simulated — no network, no API key, no LLM in the loop.
The recovery numbers (37.1%, 80.3% of the feasible oracle) come from the
evaluation harness in `evaluate.py`; the agent shift is a behaviour
demonstration on a held-out stream, not a measured uplift.
```
