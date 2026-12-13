# Motion programs

A patch runs on the clean prediction at step 65. Its output guides later denoising. Each revision starts from the same checkpoint. When combined with a controller, the patch runs after the controller.

Use metres, degrees, and zero-based frames at 30 fps. World Y points up. Initially, Z points forward and X points to the character's left. See [joint names](../kinepatch/program.py).

## Example

Briefly hold the left wrist near its highest point.

```python
h = pos("LeftHand", "y")
c = peak(h)
w = pulse(c, 9)
x = pos("LeftHand", "x")
z = pos("LeftHand", "z")
ik("LeftHand", x, at(h, c), z, 0.6, -1, -0.4, w)
```

## Operations

| Call | Effect |
|---|---|
| `rotate(joint, axis, degrees)` | Rotate the joint and its descendants about a world axis |
| `move(dx, dy, dz)` | Translate the body |
| `retime(frames)` | Resample all joints at the nearest frames |
| `ik(joint, x, y, z, px, py, pz, w)` | Move a wrist or ankle toward a target using a bend direction and weight from 0 to 1 |

Apply root and torso changes before adjusting limbs. Two-bone IK limits reach. It cannot guarantee physical contact.

## Expressions

Use one assignment or call per line. The interpreter accepts a restricted Python syntax with arithmetic, parentheses and the functions below. It rejects imports, attribute access and arbitrary function calls.

- `t`, `last`, `u` and `pi` give frame index, final index, normalized time and π.
- `sin` and `cos` take radians. Other functions include `abs`, `minimum`, `maximum` and `clip`.
- `ramp(start,end)` eases from 0 to 1. `pulse(center,width)` gives a Gaussian pulse. `curve(t0,y0,t1,y1,...)` interpolates increasing scalar keys using PCHIP.
- `pos(joint,axis)` reads a world coordinate. `peak(track)` finds the maximum frame per sample. `at(track,frame)` reads the nearest frame.

## Checks

Each `--tests` entry specifies a joint, reference joint or `World`, axis, statistic, lower and upper bounds, and a half-open frame range. This example checks for two left-hand raises.

```json
[["LeftHand","Hips","y","peaks",2,2,0,120]]
```

Use `min`, `max`, `mean`, `range` or `peaks`. Peak detection requires 9 cm prominence and seven frames between peaks. Programs without task checks retain general motion diagnostics for review.
