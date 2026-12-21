# Transcript style: how a 7A2 transmission is written down

Version: 1

Every label follows this guide: Frank's corrections (gold), the machine's merged
labels (silver), and the model's training text. ADR 0009 decision 4 sets the main
rules; this file is their one full statement. The examples are invented, never
real calls.

## The rule behind the rules

**Write what was said, in a fixed written form.**
- Not what was meant: a dispatcher's slip and correction are both written.
- Not what is likely: a word you cannot hear is marked, not guessed.

The written form (digits, spelling, capitals) is fixed so that the same words
always become the same text. A model trained on two spellings of one thing
learns neither.

## Written form

| Spoken | Written | Rule |
|---|---|---|
| paramedic engine seven fourteen | Paramedic Engine 714 | unit type words as said, capitalized; number as digits |
| ambulance seven fourteen bravo | Ambulance 714 Bravo | letters as said: the phonetic word if that was said |
| ambulance seven fourteen B | Ambulance 714B | a letter said as a letter is written as one |
| seven alpha one | 7 Alpha 1 | talkgroup: digits and the phonetic word |
| ALS one, ALS two, BLS | ALS 1, ALS 2, BLS | the level as read |
| twelve oh four | 1204 | a number said in parts is one number |
| one two zero four | 1204 | digit by digit is still one number |
| box area fourteen oh two | box area 1402 | box area number as digits |
| fourteen thirty two | 1432 | time: four digits, 24-hour |
| zero eight fifteen | 0815 | leading zero kept |
| seven oh four (a time) | 0704 | a time is always four digits, even when no leading zero is said |
| fourteen hundred hours | 1400 hours | words said around a time are kept |
| third street | 3rd Street | ordinals as digits and suffix |
| example road | Example Road | street types and directions spelled out, never Rd or N |
| chest pain | chest pain | call types in lower case, as said |

- **Unit type words** are spelled as in the county's nomenclature table, the
  `type` labels of `DEFAULT_NOMENCLATURE` in
  `mcfrs-incidents/api/mcfrs_api/parsers/unit.py`.
- **A unit type said as letters** ("PE seven fourteen") is written as said:
  "PE 714".
- **Street names** follow the county's spelling. If you are unsure of the
  spelling, write it as heard; the matcher's checks flag it.
- **Capitals:** proper nouns, unit types, phonetic words in talkgroups and
  units, and letter codes said as letters (ALS, BLS, EMS). Everything else is
  lower case.
- **Punctuation:** a comma between the items of a dispatch and between units,
  and a period at the end. Nothing else. Scoring ignores punctuation, so it
  only has to be consistent.

An invented dispatch, spoken and written:

> twelve oh four example road, cross street sample drive, chest
> pain, ALS one, paramedic engine seven fourteen, ambulance seven fourteen
> bravo, seven alpha one, box area fourteen oh two, fourteen thirty two

```
1204 Example Road, cross street Sample Drive, chest pain, ALS 1, Paramedic Engine 714, Ambulance 714 Bravo, 7 Alpha 1, box area 1402, 1432.
```

## How a dispatch is read

Dispatchers read a dispatch in a set order. Knowing it helps a listener, and the
machine's merge, tell which number is which. It is a guide to hearing, never a
reason to write something that was not said.

1. the place, if it has a name or needs describing, then the address and unit
   or floor;
2. "cross street" and the street;
3. the call type, then its level if it is medical (ALS 1, ALS 2, BLS) and
   "routine response" when it is not an emergency response;
4. the units;
5. "respond on" and the talkgroup, usually 7 Alpha 1. On a routine response
   the words are "proceed on" (Frank, 2026-12-08);
6. "box area" and its number: two to four digits, sometimes with "dash" and one
   more digit ("box area 26 dash 1"). Write what was said: "25 dash 1", "251" and
   "2501" are one box, and the scorer counts them as one (Frank, 2026-12-21;
   `mcfrs_transcribe/score.py`, `same_box`);
7. the time of day, four digits, with no seconds. It is the last thing said.

- **The box area and the time are two numbers.** Said one after the other
  ("box area eleven, seven oh five") they are "box area 11, 0705", never
  "box area 11705" or "box area 117".
- **A dispatch should always end with the time, but dispatchers are human**
  (Frank, 2026-12-08): sometimes it is left out, and a transmission can stop
  at the box area. Then no time is written, and the label is marked
  incomplete (the fields below).
- **The units fit the call.** A higher medical level brings more units, with an
  ambulance to transport:

  ```
  900 Example Road, 2nd floor, cross street Sample Drive, unconscious person, ALS 2, Paramedic Engine 714, Paramedic Engine 722, Ambulance 714 respond, 7 Alpha 1, box area 14, 2206.
  ```
- **Collisions and other outdoor calls** often open with where it is, in the
  dispatcher's words ("in front of", "in the area of", "outside"), before the
  address (Frank, 2026-12-08). Only the first word and proper nouns take a
  capital:

  ```
  In front of the Example Mart, 410 Example Pike, cross street Sample Place, personal injury collision, BLS, Ambulance 714 Bravo, Rescue Squad 714, respond 7 Alpha 1, box area 14, 1914.
  ```
- **Mutual aid** to another county names the county in place of the address,
  and again before the box area:

  ```
  Mutual aid to Example County, stroke, ALS, Ambulance 714, respond 8 Alpha 1, Example County box area 305, 0931.
  ```

## What gets written

- **Every word of speech** on the transmission, whoever is talking: dispatches,
  units calling the dispatcher, acknowledgements.
- **Repeats:** a dispatch read twice is written twice.
- **Self-corrections:** written as said ("Engine 714, correction, Engine 724").
- **Left out:** fillers ("uh", "um"), tones, data bursts and other sounds that
  are not words.

## What you cannot hear

- **`[?]`** replaces each stretch you cannot make out, one marker per
  stretch, from one syllable to several words: "Engine [?], Truck 708".
- **The roster may settle a choice the audio leaves open.** If you hear
  "fourteen" or "forty" and only one of those units exists, write that one.
  If the audio and the roster still allow two readings, write `[?]`.
- **Never fill a gap from what a dispatch usually says.** A missing time is
  not the clock time. A missing cross street is not looked up.
- `[?]` is the only marker allowed in the text.

## Beside the text: fields, not words

These are stored with the label, never typed into the text. The correction app
gives each a key.

- **Audio quality**, by ear:
  - clear: every word easy;
  - rough: noise or vocoder warble, but every word recoverable;
  - poor: some words lost.
- **Clipped:** the transmission starts or ends mid-word.
- **Overlap:** two people talk at once.
- **No speech:** only tones, carrier or noise. The text is empty.
- **Unsure:** you wrote a reading you are not sure of. The call comes back
  later, blind, for a second listen (ADR 0009, checking the labels).
- **Incomplete:** the dispatcher left out part of a dispatch, most often the
  time at the end (Frank, 2026-12-08: they should always read it, "but human
  error is real"). The text is written as said, without the missing part. The
  label is still trained on, so the model learns to write only what was said.
  This is the dispatcher's omission; a recording cut short is clipped. Labels
  saved before 2026-12-08 do not have this field; its absence there says
  nothing.

## From label to training text

- The training text is the label exactly as written here. No second
  normalization pass is needed, because the written form already is the
  model's output form.
- A label containing `[?]` is not trained on. The model must never learn to
  produce a marker, or to guess where a person could not hear. How such a call
  is scored in the test set is set by the scorer, not here.
- The 39 bake-off references were typed before this guide, in mixed forms
  (both "7 Alpha 1" and "seven alpha one", number words in some). They are
  converted to this style by machine, and Frank checks each change before they
  join the test set.

## Changing this guide

A rule change applies to every label, old and new. Gold labels are kept as typed,
with the guide version they followed, so a conversion can be redone and checked.

- **A rule change raises the version** at the top of this file, and
  `STYLE_VERSION` in `bakeoff/labels.py` with it (a test keeps the two equal).
- **Every label records the version it followed** (`style` in its record).
