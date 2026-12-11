# ADR 0010 — County addresses and places: lists the system checks against

Status: PROPOSED 2026-12-11. Takes up the "County streets" item of
`docs/RESUME.md` step 2 and the address check ADR 0005 decision 2 names but
never built. Nothing here is built.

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
