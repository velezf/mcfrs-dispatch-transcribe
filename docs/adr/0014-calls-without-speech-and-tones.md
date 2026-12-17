# ADR 0014 — Calls without speech: open mics, tones, and writing nothing

Status: ACCEPTED 2026-12-17 (Frank). Amends ADR 0009 (the short transmissions now feed the
correction queue, in part) and details ADR 0013 decision 11. The code landed the same day.

## Context

Some recordings hold nobody speaking to anybody: a radio keyed by accident, the dispatcher's
tones, static. Until this day a label could say only "no speech", and no such call trained.

- **The starting model talks over silence.** qwen3-asr-p25-0.6B writes one and the same
  sentence of small talk there: on all 15 calls of 8 seconds or more that the merge read as
  empty, and on 290 of 4,283 transmissions of 2 to 8 seconds. Parakeet wrote nothing on 259 of
  those 290. On a fireground an invented sentence is worse than a blank.
- **A likely part of the cause is ours.** The engines are run with English forced, which takes
  away Qwen's own answer for such audio, `language None`. Not tested.
- **The tones mean something.** Frank, hearing one: "this is actually the box alarm tone ... it
  probably should have its own flag, it's pretty important". Both were then measured on 9,116
  recordings of the dispatch talkgroup:

  | | sound | recordings | what follows |
  |---|---|---|---|
  | box alarm tone | three beeps at 1000 Hz, about 0.85 s each, 1.1 s from start to start | 28, and 2 clipped to two beeps | at least 24 of the 28: a fire dispatch, or units sent to a box alarm talkgroup |
  | attention tone | one steady tone at 1000 Hz, about 2 s | 50 | a dispatch within seconds, nearly always |

  By Frank, the attention tone is for a unit dispatched while out of quarters, and the dispatch
  then usually opens with "attention". In our transcripts the word follows 2 of the 50. Whether
  it is not said or not transcribed is open.

## Decision

1. **Four kinds, not one.** Beside the text a label can carry `no_speech`, `open_mic`,
   `alarm_tone` and `attention_tone`:
   - **no speech:** static or silence;
   - **open mic:** a radio keyed by accident; background noise, no message;
   - **box alarm tone:** always three beeps (Frank). Two is the same tone in a clipped
     recording, marked `clipped` as well;
   - **attention tone:** one steady tone.
   The last three go with `no_speech` unless somebody can be heard; then the words are written.
2. **They stay out of the style guide,** which the merge prompt includes: they are about what a
   recording is, not how to write it, and the prompt should not change for them.
3. **The tones are found by measurement, not by a model:** `bakeoff/tones.py`. It matched a
   separate scan on all 28 three-beep recordings with none extra, and all 8 tone calls
   Frank then saved with a tone marked agreed with it.
4. **Calls without speech train on writing nothing,** tones and open mics included: the prefix
   the model is run with and an empty text. Gold does, and silver whose check passed.
5. **Two checks make an empty silver pass, unheard** (Frank):
   - qwen3-asr-p25-0.6B wrote its stock sentence and Parakeet wrote nothing;
   - the recording is a tone and too short to hold anything else (4.0 s for the box alarm
     tone, 2.8 s for the attention tone).
   An empty draft from the merge passes neither by itself and does not train. Where Parakeet
   wrote something and there is no tone, a person listens.
6. **No rule makes gold.** On dev and test days these calls never train, and are scored only once a
   person saved them; any text there is a false report (ADR 0013 decision 4).
7. **The split stays the shift day.** Calls are not moved to even out the tones, though only 4 of
   the 50 attention tones fall on held-out days.

## Consequences

- **The training set when this was written:** 197 of 1,766 training calls have an empty text,
  about 11 %: 182 by the checks, 15 gold. Nobody knows the right share. Too few and the stock
  sentence may survive; too many and the model may go quiet on faint speech. Dev shows
  both, as false reports and as missed words.
- **The first check is lightly tested.** Of 17 such calls a person had heard, none held words, which
  leaves room for an error rate of some 15 %. Listening to a random sample would narrow it.
- **An open mic nobody ticks is stored as plain "no speech".** It trains the same; a count of
  open mics is a lower bound.
- **A false-report score is not fair to the starting model.** Most of the short held-out calls
  were picked because it fails on them. Between trained models the comparison holds.
- **Order matters.** A labeling update writes the corpus manifest anew with calls of 8 seconds or
  more, which drops the short ones; labels are untouched. The step that applies the checks puts
  them back, and is not in this repository yet. Dataset builds come after it.
- **Beyond training:** the box alarm tone is heard before the dispatcher speaks, so a live system
  could announce a box alarm ahead of the words. Nothing is built for that.

## Alternatives considered

- **Leave them out of training,** as before: the model never sees that silence has an answer.
- **Train with `language None`,** Qwen's own form: our runs write the English prefix for the
  model, so it would learn an answer it never gets to give.
- **Stop forcing English:** may fix part of it with no training. Worth a test on these calls.
- **Drop quiet audio before the model:** a loudness threshold removes real dispatches here
  (ADR 0013, measurement 6).
- **One "no speech" mark for all:** simpler, and it loses the box alarm.

## Open

- The real training run: no run has used an empty text yet.
- The same calls without English forced.
- Open mics on tactical talkgroups, where Frank says they are common.
