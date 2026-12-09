# Campus Destination Alias & Vosk OOV Report

Model audited: `models/vosk/vosk-model-small-en-us-0.15` (`vosk_model_find_word`).

## Summary

- **Total destinations:** 14
- **Destinations fully in-vocabulary (0 OOV words):** 6 (`City Central Library`, `Blind School`, `Post Office`, `Exhibition Center`, `Rice Mill`, `Main Gate`)
- **Destinations with OOV words:** 8 (`Dining Hall`, `Shivakumar Swamiji Gadduge`, `Shri Atavi Shivayogi Gadduge`, `High School`, `Samudaya Bhavana`, `Guest House`, `Kalyana Mantapa`, `Kalyani`)
- **Total distinct OOV words:** 25 (`atavi`, `bhavana`, `bhojana`, `gaddige`, `gaddugay`, `gadduge`, `gosala`, `kalyana`, `kalyani`, `mandapa`, `mantapa`, `nivas`, `prasada`, `pushkarini`, `samadhi`, `samudaya`, `shivakumar`, `shivakumara`, `shivayogi`, `siddaganga`, `siddalingeshwara`, `siddeshwara`, `swamiji`, `uddaneshwara`, `yatri`)
- All 8 OOV destinations now include in-vocabulary English phonetic soundalikes under `vosk_aliases` in `destinations.json`. Both `build_nav_command_grammar()` (Vosk fixed grammar) and `match_destination()` (`turn_by_turn.py` and `turn_by_turn_core.py`) include `vosk_aliases`, yielding 370 in-vocab grammar phrases and allowing all 14 destinations to be reached through Vosk alone (`Whisper` disabled).

## Out-of-Vocabulary (OOV) Audit & Soundalike Table

| Destination (`spoken_name`) | OOV Words in `vosk-model-small-en-us-0.15` | Existing In-Vocab Aliases | Added In-Vocab Soundalikes (`vosk_aliases`) |
|---|---|---|---|
| **City Central Library** | None | `city central library`, `library`, `central library`, `city library`, `reading room` | — |
| **Dining Hall** | `bhojana`, `prasada` | `dining hall`, `dining`, `mess`, `canteen` | `bo john shala`, `bo ja na shala`, `bo john a shala`, `bow john a shala`, `go na shala`, `go to na shala`, `pra sad a`, `pra sad`, `press odd`, `food hall`, `dining room` |
| **Shivakumar Swamiji Gadduge** | `gaddige`, `gaddugay`, `gadduge`, `samadhi`, `shivakumar`, `shivakumara`, `swamiji` | *(None before)* | `shiva kumar`, `she va kumar`, `shave kumar`, `shiva kumar swami ji`, `shiva kumar swami gee`, `shiva kumar good egg`, `she va kumar good egg`, `shiva kumar gaddy gay`, `shiva kumar god do gay`, `shave kumar swami ji god do gay`, `shave kumar god do gay`, `main good egg`, `main gaddy gay`, `some a dee`, `somebody`, `main shrine`, plus ambiguous `good egg`, `gaddy gay` |
| **Blind School** | None | `blind school`, `school for the blind`, `visual school` | — |
| **Shri Atavi Shivayogi Gadduge** | `atavi`, `gaddige`, `gaddugay`, `gadduge`, `shivayogi` | *(None before)* | `at a vee`, `ah ta vee`, `shri at a vee`, `sri at a vee`, `at a vee good egg`, `at a vee gaddy gay`, `at a vee shiva yogi`, `at a vee shiva yogi good egg`, `at a vee shiva yogi gaddy gay`, `or to vee shiva yogi god do gay`, `or to be god do gay`, `yogi shrine`, plus ambiguous `good egg`, `gaddy gay` |
| **High School** *(Shri Siddalingeshwara Residential High School)* | `siddalingeshwara` | `high school`, `residential high school` | `sid a ling high school`, `sid ling high school`, `sit darling high school`, `sit darling ish war high school`, `sid a ling ish war high school`, `shri sid high school`, `sri sid high school` |
| **Post Office** | None | `post office`, `indian post office`, `india post`, `mail office` | — |
| **Samudaya Bhavana** *(Sri Uddaneshwara Samudaya Bhavana)* | `bhavana`, `samudaya`, `uddaneshwara` | `bhavan` | `some day a bhavan`, `sam you day a bhavan`, `some uh day uh ba van`, `somebody up have enough`, `the nice what a bhavan`, `ooh dan ish war bhavan`, `danish war bhavan`, `community hall`, `assembly hall` |
| **Guest House** *(Gosala Siddeshwara(mutt) Guest House)* | `gosala`, `nivas`, `siddeshwara`, `yatri` | `guest house`, `mutt guest house` | `go sala guest house`, `go sa la guest house`, `sid ish war guest house`, `ya tree ni vas`, `yah three new us`, `guest lodge` |
| **Kalyana Mantapa** *(Siddaganga kalyana mantapa)* | `kalyana`, `mandapa`, `mantapa`, `siddaganga` | `marriage hall` | `wedding hall`, `function hall`, `call ya na man top a`, `kelly ana man top a`, `call ya na man da pa`, `kelly ana man da pa`, `cal yani man top a`, `cal yani man da pa`, `cal yani monday but`, `man top a`, `man da pa`, `sid ganga hall` |
| **Exhibition Center** | None | `exhibition center`, `exhibition centre`, `exhibition`, `museum` | — |
| **Rice Mill** | None | `rice mill`, `mill` | — |
| **Kalyani** | `kalyani`, `pushkarini` | `pond`, `temple tank` | `call young e`, `kelly ani`, `kelly annie`, `cal yani`, `call yanni`, `galliani`, `push car in e`, `push gardening` |
| **Main Gate** | None | `main gate`, `gate`, `main entrance`, `entrance gate`, `front gate`, `campus gate` | — |

## Vosk-Only Voice Reachability Verification (`ve.model = None`)

All 20 offline spoken WAV fixtures in `tests/fixtures/vosk_voice/` (`16 kHz` mono PCM16, Whisper disabled) routed cleanly to their target destination through Vosk grammar recognition alone (`0/20` failures):

| Fixture | Spoken Input | Vosk Grammar Transcript | Routed Destination Reply | Result |
|---|---|---|---|---|
| `01_city_central_library` | `take me to city central library` | `take me to city central library` | `City Central Library. 685 steps. Starting.` | PASS |
| `02_dining_hall` | `take me to bhojana shala` | `take me to go to na shala` | `Dining Hall. 646 steps. Starting.` | PASS |
| `03_shivakumar_gadduge` | `take me to shivakumar swamiji gadduge` | `take me to shave kumar swami ji god do gay` | `Shivakumar Swamiji Gadduge. 427 steps. Starting.` | PASS |
| `04_blind_school` | `take me to blind school` | `take me to blind school` | `Blind School. 1050 steps. Starting.` | PASS |
| `05_atavi_gadduge` | `take me to atavi shivayogi gadduge` | `take me to or to vee shiva yogi god do gay` | `Shri Atavi Shivayogi Gadduge. 425 steps. Starting.` | PASS |
| `06_high_school` | `take me to high school` | `take me to high school` | `High School. 226 steps. Starting.` | PASS |
| `07_post_office` | `take me to post office` | `take me to post office` | `Post Office. 509 steps. Starting.` | PASS |
| `08_samudaya_bhavana` | `take me to samudaya bhavana` | `take me to somebody up have enough` | `Samudaya Bhavana. 570 steps. Starting.` | PASS |
| `09_guest_house` | `take me to gosala guest house` | `take me to bo shala guest house` | `Guest House. 748 steps. Starting.` | PASS |
| `10_kalyana_mantapa` | `take me to kalyana mantapa` | `take me to cal yani monday but` | `Kalyana Mantapa. 119 steps. Starting.` | PASS |
| `11_exhibition_center` | `take me to exhibition center` | `take me to exhibition centre` | `Exhibition Center. 990 steps. Starting.` | PASS |
| `12_rice_mill` | `take me to rice mill` | `take me to rice mill` | `Rice Mill. 774 steps. Starting.` | PASS |
| `13_kalyani` | `take me to kalyani` | `take me to galliani` | `Kalyani. 600 steps. Starting.` | PASS |
| `14_main_gate` | `take me to main gate` | `take me to main gate` | `Main Gate. 1 steps. Starting.` | PASS |
| `15_kalyani_soundalike_1` | `take me to call young e` | `take me to call young e` | `Kalyani. 600 steps. Starting.` | PASS |
| `16_kalyani_soundalike_2` | `take me to kelly ani` | `take me to kelly annie` | `Kalyani. 600 steps. Starting.` | PASS |
| `17_gadduge_soundalike_1` | `take me to shiva kumar good egg` | `take me to she va kumar good egg` | `Shivakumar Swamiji Gadduge. 427 steps. Starting.` | PASS |
| `18_gadduge_soundalike_2` | `take me to at a vee gaddy gay` | `take me to at a vee gaddy gay` | `Shri Atavi Shivayogi Gadduge. 425 steps. Starting.` | PASS |
| `19_kalyana_mantapa_soundalike` | `take me to call ya na man top a` | `take me to call ya na man top a` | `Kalyana Mantapa. 119 steps. Starting.` | PASS |
| `20_siddalingeshwara_high_school` | `take me to siddalingeshwara high school` | `take me to sit darling ish what a high school` | `High School. 226 steps. Starting.` | PASS |

Notes:
- Bare `"take me to good egg"` and `"take me to gaddy gay"` trigger the Gadduge disambiguation prompt (`"Did you mean Shivakumar Swamiji Gadduge or Shri Atavi Shivayogi Gadduge?"`), which can be resolved via Vosk in-vocabulary follow-ups (`"shiva kumar"`, `"at a vee"`, `"first"`, or `"second"`).
