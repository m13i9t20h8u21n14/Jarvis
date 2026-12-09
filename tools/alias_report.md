# Campus Destination Alias & Vosk OOV Report

Model audited: `models/vosk/vosk-model-small-en-us-0.15` (`vosk_model_find_word`, `SetWords(True)`).

## Summary

- **Total destinations:** 14
- **Destinations fully in-vocabulary (0 OOV words):** 6 (`City Central Library`, `Blind School`, `Post Office`, `Exhibition Center`, `Rice Mill`, `Main Gate`)
- **Destinations with OOV words:** 8 (`Dining Hall`, `Shivakumar Swamiji Gadduge`, `Shri Atavi Shivayogi Gadduge`, `High School`, `Samudaya Bhavana`, `Guest House`, `Kalyana Mantapa`, `Kalyani`)
- **Total distinct OOV words:** 25 (`atavi`, `bhavana`, `bhojana`, `gaddige`, `gaddugay`, `gadduge`, `gosala`, `kalyana`, `kalyani`, `mandapa`, `mantapa`, `nivas`, `prasada`, `pushkarini`, `samadhi`, `samudaya`, `shivakumar`, `shivakumara`, `shivayogi`, `siddaganga`, `siddalingeshwara`, `siddeshwara`, `swamiji`, `uddaneshwara`, `yatri`)
- **Distinctive-Word Collision Rule (Zero Collisions):** Generic place nouns/stop words (`hall`, `house`, `school`, `gate`, `office`, `centre`, `center`, `room`, `the`, `sri`, `shri`, `to`, `a`, `an`, `for`, `of`, `and`, `or`, `in`, `at`, `main`) are ignored when checking collisions. Only distinctive words are compared across destinations: **0** shared distinctive words and **0** one-distinctive-word-apart collisions exist across `vosk_aliases` and the restored plain-English aliases (`food hall`, `dining`, `wedding hall`, `function hall`, `community hall`, `guest lodge`, `pond`, `water tank`).

## Removed Colliding / Risky `vosk_aliases`

| Destination | Removed Alias(es) | Reason Removed |
|---|---|---|
| **Shivakumar Swamiji Gadduge** | `"somebody"`, `"some a dee"` | Requested removal (`"somebody"` is a common everyday word and collided with `"somebody up have enough"`) |
| **Shivakumar Swamiji Gadduge** / **Shri Atavi Shivayogi Gadduge** | `"good egg"`, `"gaddy gay"`, `"main shrine"`, `"yogi shrine"`, shared `"shiva"` / `"god do gay"` overlap | Shared identical tokens or were 1 word apart across the two Gadduges; Shivakumar kept `"shiva"`, `"good egg"`, `"god do get"` while Atavi kept `"at a vee"`, `"gaddy gay"`, `"yogi"` |
| **Dining Hall** | `"dining room"`, `"go na shala"`, `"go to na shala"`, `"bo ja na shala"`, `"bo john a shala"`, `"bow john a shala"`, `"bau john a shala"` | `"go ..."` shared `"go"` with Guest House and `"go to"` prefix; `"na"` spliced with `"go to"` (`"bo jonah shala"` / `"bow jonah shala"` used instead; `"food hall"` & `"dining"` restored) |
| **High School** | `"sid a ling high school"`, `"sid ling high school"`, `"sit darling ish war high school"`, `"sid a ling ish war high school"`, `"shri sid high school"`, `"sri sid high school"`, `"sit darling day high school"`, `"seeta ling high school"` | Shared `"sid"`, `"ish"`, `"war"`, `"day"` across other destinations (`"seeta"` was also OOV) |
| **Samudaya Bhavana** | `"assembly hall"`, `"somebody up have enough"`, `"ooh dan ish war bhavan"`, `"danish war bhavan"` | Shared `"somebody"`, `"ish"`, `"war"` (`"community hall"` restored) |
| **Guest House** | `"sid ish war guest house"`, `"ya tree ni vas"`, `"bo shala guest house"` | Shared `"sid"`, `"ish"`, `"war"`, `"ya"`, `"bo"`, `"shala"` (`"guest lodge"` restored) |
| **Kalyana Mantapa** | `"sid ganga hall"`, `"call ya na man top a"`, `"kelly ana man top a"`, `"call ya na man da pa"`, `"kelly ana man da pa"`, `"cal yani man top a"`, `"cal yani man da pa"`, `"cal yani monday but"`, `"cali month up"` | Shared `"sid"`, `"up"`, and overlapped `"call"`, `"kelly"`, `"cal"`, `"yani"` with `Kalyani` (`"wedding hall"` & `"function hall"` restored) |
| **Kalyani** | `"cal yani"`, `"call yanni"` | Close overlap with `Kalyana Mantapa`; retained clean `"call young e"`, `"kelly ani"`, `"kelly annie"`, `"galliani"`, `"push car in e"`, `"push gardening"` |

## Out-of-Vocabulary (OOV) Audit & Soundalike Table

| Destination (`spoken_name`) | OOV Words in `vosk-model-small-en-us-0.15` | Existing In-Vocab Aliases | Clean In-Vocab `vosk_aliases` |
|---|---|---|---|
| **City Central Library** | None | `city central library`, `library`, `central library`, `city library`, `reading room` | — |
| **Dining Hall** | `bhojana`, `prasada` | `dining hall`, `dining`, `food hall`, `mess`, `canteen` | `bo jonah shala`, `bow jonah shala`, `bo john shala`, `pra sad`, `press odd` |
| **Shivakumar Swamiji Gadduge** | `gaddige`, `gaddugay`, `gadduge`, `samadhi`, `shivakumar`, `shivakumara`, `swamiji` | *(None before)* | `shiva kumar`, `she va kumar`, `shave kumar`, `shiva kumar swami ji`, `shiva kumar swami gee`, `shiva kumar good egg`, `she va kumar good egg`, `shiva kumar god do get`, `shave kumar swami ji god do get`, `shave kumar god do get`, `main good egg` |
| **Blind School** | None | `blind school`, `school for the blind`, `visual school` | — |
| **Shri Atavi Shivayogi Gadduge** | `atavi`, `gaddige`, `gaddugay`, `gadduge`, `shivayogi` | *(None before)* | `at a vee`, `ah ta vee`, `shri at a vee`, `sri at a vee`, `at a vee gaddy gay`, `at a vee yogi`, `at a vee yogi gaddy gay`, `or to vee yogi`, `or to vee yogi gaddy gay` |
| **High School** *(Shri Siddalingeshwara Residential High School)* | `siddalingeshwara` | `high school`, `residential high school` | `sit darling high school`, `sit darling esh high school`, `sita ling high school` |
| **Post Office** | None | `post office`, `indian post office`, `india post`, `mail office` | — |
| **Samudaya Bhavana** *(Sri Uddaneshwara Samudaya Bhavana)* | `bhavana`, `samudaya`, `uddaneshwara` | `bhavan`, `community hall` | `some day a bhavan`, `sam you day a bhavan`, `some uh day uh ba van`, `some up have enough`, `the nice what a bhavan`, `u danish bhavan`, `danish bhavan` |
| **Guest House** *(Gosala Siddeshwara(mutt) Guest House)* | `gosala`, `nivas`, `siddeshwara`, `yatri` | `guest house`, `guest lodge`, `mutt guest house` | `go sala guest house`, `go sa la guest house`, `go saw la guest house`, `yah three new us`, `yat ree ni vas` |
| **Kalyana Mantapa** *(Siddaganga kalyana mantapa)* | `kalyana`, `mandapa`, `mantapa`, `siddaganga` | `marriage hall`, `wedding hall`, `function hall` | `calais man top a`, `calais man da pa`, `calais monday but`, `cali man top`, `cali monday but`, `man top a`, `man da pa`, `see da ganga` |
| **Exhibition Center** | None | `exhibition center`, `exhibition centre`, `exhibition`, `museum` | — |
| **Rice Mill** | None | `rice mill`, `mill` | — |
| **Kalyani** | `kalyani`, `pushkarini` | `pond`, `water tank`, `temple tank` | `call young e`, `kelly ani`, `kelly annie`, `galliani`, `push car in e`, `push gardening` |
| **Main Gate** | None | `main gate`, `gate`, `main entrance`, `entrance gate`, `front gate`, `campus gate` | — |

## Confidence Gate, Safety Confirmation & Logging Rules

1. **Vosk `SetWords(True)` Confidence Check (`voice_engine.py`, `turn_by_turn.py`, `turn_by_turn_core.py`)**:
   - Averages word confidence across recognized tokens (`result[*].conf`).
   - Immediate start only when: exact match (`is_exact == True`) AND `avg_conf >= 0.8` AND NOT a water hazard.
   - Otherwise asks `"Did you mean <place>? Say yes or no."` using `vosk_yesno_rec` (`["yes", "yeah", "yep", "no", "nope", "[unk]"]`).
   - `"yes"` starts navigation; `"no"` responds `"Say the place name again."`
2. **Kalyani Safety Confirmation**:
   - Destinations with `is_water == True` (`Kalyani`) ALWAYS ask `"Did you mean Kalyani? Say yes or no."` before starting navigation regardless of confidence.
3. **Whisper / Text Fallback Matching (`match_destination_detailed`)**:
   - Exact + fuzzy matching first; if fuzzy falls below threshold, runs pure-Python Double Metaphone (`double_metaphone`, `phonetic_match_score`). Non-exact fuzzy/phonetic hits (e.g. `"rice milk"` -> `"Did you mean Rice Mill? Say yes or no."`) always require confirmation.
4. **Unmatched / Rejected Command Log (`logs/unmatched_commands.csv`)**:
   - Columns: `time`, `heard text`, `best guess`, `confidence`, `yes/no answer`.
