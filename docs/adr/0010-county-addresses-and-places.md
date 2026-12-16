# ADR 0010 — County addresses and places: lists the system checks against

Status: ACCEPTED 2026-12-16 (Frank), with the order of "Measured 2026-12-15". Takes up the "County streets" item of
`docs/RESUME.md` step 2 and the address check ADR 0005 decision 2 names but
never built. What is built: "As built" at the end.

## Context

- **Frank, 2026-12-11:** the platform should know the MCFRS-specific things:
  unit numbers, county addresses, common call locations, the dispatch
  structure. Units and structure have a home already (the roster, the style
  guide, training in ADR 0009). Addresses and places do not.
- **The address is the one dispatch field never scored.** ADR 0001: "The
  address is not scored until geocoding exists." ADR 0005 decision 2 says an
  address "must geocode to a county address point"; the matcher returns the
  address as said and checks nothing.
- **A speech model cannot learn the county's addresses from audio.** It
  learns a street it hears often. The county has thousands of street names
  and hundreds of thousands of addresses; the archive gains 500 to 1,000
  dispatches a day (ADR 0009, Context).
- **A dispatch opens with the place when it has a name**
  (`docs/transcript-style.md`, "How a dispatch is read"): a school, a nursing
  home, a shopping center. Engines garble those names like street names.
- **Frank, 2026-12-04** (RESUME step 2): snap the extracted street to the
  county's centerline layer in code, narrowed by the box area; do not put the
  list in the prompt, it is too large to choose from reliably.
- **The county publishes the lists.** Its public GIS service,
  `https://gis3.montgomerycountymd.gov/arcgis/rest/services/GDX`, measured
  2026-12-11 (layer 0 of each, feature counts):

  | Layer | Features | What it gives |
  |---|---|---|
  | `street_centerline` | 50,541 segments, 9,348 street names | name, type, direction, address ranges left and right, ZIP, municipality |
  | `buildings` | 347,246 footprints | address number, street, ZIP, postal city; a building name on some (not counted) |
  | `fire_box` | 1,241 polygons | the box area (`BEAT`, four digits), battalion |
  | `hospital_pts` | 17 | name, address |
  | `school_public_pts` | 215 | name, address |
  | `school_private_pts` | 412 | address |
  | `assisted_living_pts` | 264 | not inspected |
  | `shopping_ctr` | 195 | name, address |
  | `park_facility` | 750 | name, address |
  | `landmark_PLOI_pts` | 343 | name, type (transit stations and others), address |

  The service answers 1,000 features a request. Its terms of use for a
  product a county would buy were not checked.

## Decision

1. **Three lists, each from the county's layers above:**
   - **streets:** every street name with its address ranges, ZIP and
     municipality (`street_centerline`);
   - **address points:** number, street, ZIP and location (`buildings`);
   - **named places:** name, kind, address and location (the hospital,
     school, assisted living, shopping center, park and landmark layers, and
     the building names).
2. **They are imported, never committed, and live in `mcfrs-incidents`,**
   like its hydrants (`api/bin/import-hydrants`): an import script per list,
   a table or snapshot, re-run to refresh. This repo reads them through the
   pinned `mcfrs-api`, as it reads the roster. Which layers a deployment
   imports is configuration, so another county brings its own (ADR 0006).
3. **Every address the system reports is checked in code, after the guess:**
   - the street must be on the streets list;
   - the number must be an address point, or inside a segment's range;
   - the cross street, when read, must meet that street;
   - the box area read in the dispatch must be the fire box the address
     falls in.

   The result is recorded per call: resolved to a point, street only, or not
   found. A failed check flags the call (ADR 0009 decision 2); **code never
   replaces what was said with the nearest list entry.**
4. **Claude gets candidates per call, not the lists.** Before the merge and
   the match, code looks up the few streets and places that sound like what
   the engines wrote, narrowed by the box area when it is legible, and adds
   them to the request. The instruction is the roster's: a candidate settles
   a choice between readings; nothing is written that no engine supports.
   This moves the street part of RESUME's "retrieval beside training" from
   kept in mind to planned.
5. **Common call locations are counted from our own corrected calls:** a
   table of place or address against how often it was dispatched, built on
   the Pi from gold labels, test shift days left out. It lives in `corpus/`
   and never enters a repository. It orders candidates (decision 4); it is
   never evidence that a place was said. Candidates drawn from it may go to
   Claude with a call's request (Frank, 2026-12-11); the rule is in
   `CLAUDE.md`.
6. **The address is scored** once decision 3 exists: it passes when it
   resolves to the right address point (ADR 0001's rule), reported with the
   other fields against the 99 % bar.
7. **Order of building:** the streets import and the street check; address
   points and the box area check; named places; candidates in the merge and
   match requests; the counted locations. Each test-first, the first two in
   `mcfrs-incidents`.

## Alternatives considered

- **The whole street list in the prompt:** 9,348 names. Rejected on
  2026-12-04: too many to choose from reliably, and it invites a plausible
  wrong street.
- **An outside geocoder** (a maps API, a hosted Nominatim): sends the
  addresses of real calls to another company. Rejected under this repo's
  rule on what leaves the deployment.
- **OpenStreetMap extracts, self-hosted:** no address ranges of the county's
  quality, and not the names the county's own dispatch system uses. Kept as
  a fallback for the neighboring counties (Open).
- **Training alone:** see Context; it cannot cover the list.
- **The speech model given streets as context:** an experiment after the
  first training run of qwen3-asr-p25-0.6B-mcfrs, as ADR 0009 measures the
  roster. Not the plan of record.

## Consequences

- The address becomes a field with a check, so it can count toward the bar
  and be flagged when it fails.
- A wrong candidate is the new risk: a real street that was not the one
  said. The guards are decision 4's rule (an engine must support it) and
  decision 3's box area check.
- `mcfrs-incidents` gains three imports and their tables; the pin in this
  repo's `pyproject.toml` moves when they land.
- The lists go stale as the county builds. The imports are re-run; how
  often is Open.

## Open

- ✅ **Counted locations to Claude** (Frank, 2026-12-11: yes): candidates
  drawn from the counted locations of decision 5 may be sent.
- **Terms of use** of the county's GIS data in a product sold to a county.
- **Apartments and units:** whether `buildings` has one row per address or
  per structure was not checked. Dispatches give apartment numbers.
- **Highways and intersections:** "Interstate 270 at mile marker" and "at
  the intersection of" have no address point. Intersections can be derived
  from the centerlines; mile markers need another source.
- **Mutual aid:** calls into neighboring counties, the District and
  Virginia name places these layers do not hold.
- **How names are said:** "Georgia Avenue" is one row; "355" and "Rockville
  Pike" are the same road. The centerline's `ROUTE_NUMBER` may cover it; not
  checked.
- **Refresh:** how often the imports re-run.
- **The number 0010** was taken on a branch while other work was open in
  the main checkout; renumber at merge if that work claims it first (Frank,
  2026-12-11: ok).

## Measured 2026-12-15: a pilot of decisions 3 and 4

Frank, 2026-12-15: could the merge use "context clues from the map", the building's name or
the cross streets found from the address; and a final check that the street names "are
actually in the county". A pilot outside the repository, on the Pi; no label was changed.

- **Start from the address.** On 176 corrected calls off the test days, drafts lose 1.3 % of
  the words of an address, 3.7 % of the cross street, 5.2 % of the box area, 10.1 % of the
  place name. So code finds the address in the engines' text and looks the rest up from it.
- **What the lists hold,** when the address was found (86 of the 111 that are on the map):
  the cross street read is among the six nearest in 79 of 82; the place name in 13 of 47,
  and in 22 of 47 with the names past calls gave that address (decision 5).
- **The box area is often read without its zero:** box 2202 as 222. Nine of the ten
  mismatches with the map were this; the engines turn it into "22 dash 2".
- **102 calls merged three ways** (no clues; the map; the map and past calls), against gold:

  | | no clues | map | map and past calls |
  |---|---|---|---|
  | streets named that the county lacks | 9 % | 0 % | 1 % |
  | word errors | 5.6 % | 6.4 % | 5.9 % |
  | the same, sound-alike spellings counted as equal | 5.0 % | 4.9 % | 4.4 % |
  | drafts with a marker | 25 | 19 | 15 |
  | drafts passing the silver checks | 47 | 49 | 54 |

  Neither difference in word errors clears its interval (map and past calls against none,
  spelling set aside: -0.6 points, -1.3 to 0.0).
- **The gold needs a spelling pass first.** 11 % of the streets it names are not on the
  county's list, so a draft that spells one as the county does is scored wrong.
- **The street check belongs in the silver checks as a flag with a suggestion,** not a
  rejection: about 195 of 1,160 passing training drafts name a street the county likely
  spells otherwise, but some real streets are missing from the list.
- **The risk named under Consequences is real:** a few drafts took a listed street or place
  that only sounds like the one said.

Order, accepted 2026-12-16: Frank reviews about 70 street names in gold; the clues and
the check are built; failing and misspelled training drafts are merged again.

## As built

**2026-12-16:**
- **Spellings in gold.** Frank approved the county's spelling for 36 street names that sound
  the same; 41 calls got a new gold revision on the Pi, test days included. Another 52 calls
  wait for his ear: 47 with a name the list lacks, 6 with a house number it does not show on
  the street, one of them both.
- **The streets list and the check on a street and its number** (decisions 1 to 3) are written
  in `mcfrs-incidents`, `api/mcfrs_api/services/streets.py`, into a snapshot file. Whether a cross
  street meets the street, address points and the box area are not built.
- **Drafts are checked against it** (`mcfrs_transcribe/street_check.py`, whose header has what
  a flag was worth on gold). A flag is shown on the correction page and does nothing else: a
  flagged draft still trains if it passes the silver checks. Whether it should is open.
- **A one-time correction of the drafts** (Frank, 2026-12-16), by a script outside the
  repository. For each of the 900 flagged drafts Claude chose among up to eight listed names, by
  sound, with the map's facts beside them (has that number, meets the address's street nearby), or
  kept the draft's; code changed that name and nothing else. A choice was used only when the map
  supported it or the spelling was nearly the same: 660 streets in 623 drafts, 197 of them drafts
  that train. 330 drafts are still flagged. Tried first on 41 streets of corrected calls off the
  test days, without that last rule: 22 put right, 9 left right, 2 still wrong, and 8 moved away
  from gold spellings that themselves wait to be checked again.
