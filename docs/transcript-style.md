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
