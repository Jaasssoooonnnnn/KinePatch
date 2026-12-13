# Reading the comparison

The [animation](comparison.gif) shows sample 0 from Kimodo and KinePatch alongside the single code-only Fable 5.2 clip available for each prompt. All three use the same mannequin, camera, and playback speed. Props follow estimated hand positions. No extra hand constraints were applied during rendering.

| Measurement | Kimodo | Fable 5.2 | KinePatch |
|---|---:|---:|---:|
| Sprint speed / forward lean | 3.38 m/s · 16.8° | 7.69 m/s · 21.4° | **7.92 m/s · 31.0°** |
| Nods / pitch range | 0 · 5.3° | 3 · 33.7° | **3 · 34.7°** |
| Full strokes / mean wrist drop | 0 · — | 4 · 34.3 cm | **4 · 45.6 cm** |
| Motion peaks / median palm gap | 1 · 72.6 cm | 3 · 12.3 cm | **3 · 10.9 cm** |

Dots mark detected events. Sprint speed uses the middle of the clip. Nods use head pitch relative to the chest. A full hammer stroke runs from near shoulder height to waist height. The last row counts peaks in hand motion. Zero means no event met the threshold.

These examples use task-specific controllers. They do not measure perceived naturalness, mesh collisions, or generalization to new prompts.

## Prompts

1. A person sprints at full speed, much faster than jogging, body leaning far forward, long powerful strides, knees driving high and arms pumping hard forward and back.
2. A person stands still with the arms relaxed at the sides and nods the head clearly up and down three times, bending the neck forward each time.
3. A blacksmith stands in place and repeatedly swings a hammer with the right arm, raising it to shoulder height and striking down onto something at waist height in front of the body, four times.
4. A person holding a long sword with both hands together on the grip performs three powerful slashes in a row: a diagonal slash down from the right shoulder, a diagonal slash up from the lower left, then a horizontal slash across.
