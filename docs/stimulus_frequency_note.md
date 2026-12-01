# The test patch's stripe frequency: a note for the supervisor (1 Dec 2026)

No data in this note. The decision is the supervisor's; the app's default stays the
proposal's stimulus (2° Gabor, 4 c/°) until then.

## The problem, in plain words

On the lab screen (10 cd/m² background, 57–60 cm), healthy eyes do not see the 4 c/°
patch far from the + even at the strongest contrast the screen can show:

- strong patches are seen about 9 times in 10 at 3–9°, less at 12°, about 7 of 9 at
  15–18°, and **0 of 7 at 21–24°**;
- a valid healthy run (1 Dec) left 6 of 8 points at 15° and **8 of 8 at 21°** "not seen".

So a healthy eye already shows a red "not seen" ring at 15–21°. In a patient, real loss
out there cannot be told apart from the test's own limit; only the centre and the 9°
ring can be read today. This is the stimulus, not the eyes: fine stripes (4 c/°) are
near the resolution and contrast limit of the healthy periphery, and with sigma 0.33°
only 4–6 stripes are visible, so there is little area to sum over.

## What a lower frequency (2 c/°, or 1.5 c/°) would change

| | 4 c/° (now) | 2 c/° |
|---|---|---|
| Periphery (15–21°) | at or beyond the healthy limit | expected to be seen by healthy eyes (to be measured: preset 6) |
| The proposal | as written | a change to the stimulus; needs the supervisor's approval |
| Block 2 | 4 c/°, matches Block 1 | Block 2 is still 4 c/°: either Block 2 follows (one stimulus across blocks), or Block 1's thresholds no longer describe Block 2's patch exactly (the app warns when they differ) |
| Normal table | the table built so far | must be rebuilt at 2 c/° (the app never uses a 4 c/° table for 2 c/°) |
| Blur (glasses, distance) | strongly affected | much less affected: good for people who wear glasses |
| Seen as a brightness blob instead of stripes | no | no: the code removes the patch's mean (DC), and a 2° patch at 2 c/° still has about 4 stripes. At 1 c/° only about 2 stripes remain, so 1 c/° is closer to a blob |
| Comparability with earlier runs | — | none: 2 c/° runs must not be compared with 4 c/° runs (the app refuses to compute differences) |

## How to decide with data

Run the same healthy volunteer, same eye, same day, with **preset 4** (4 c/°) and
**preset 6** (2 c/°, marked "TRIAL ONLY"), then

    python\specvis.bat compare-stimulus <preset 4 run> <preset 6 run>

It writes, per ring (3, 9, 15, 21°), the points "not seen at maximum", the mean dB and
the test time, with the two maps side by side (in python/output/docs/, never in git).

Until a decision, the maps can show not-seen points at or beyond 15° as hatched grey
"beyond test range" instead of red (setting `healthy_limit_ecc_deg`, off by default;
display only, no score changes).

## Recommendation (ours, for discussion; not a decision)

Measure first (preset 4 vs 6 on 2–3 healthy volunteers). If 2 c/° removes most of the
healthy "not seen" points at 15–21° without lengthening the test much, use **2 c/° for
Block 1 and Block 2 together**, so one stimulus runs through the whole study, and
rebuild the normal table at 2 c/°. Avoid going below 1.5 c/° (too few stripes in a 2°
patch). If the proposal's 4 c/° must stay, report only the central 9° as interpretable
and switch on "beyond test range" at 15° on the maps.
