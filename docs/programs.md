# Motion programs

A patch runs on the clean prediction at step 65. Its output guides later denoising. Each revision starts from the same checkpoint. Automatic runs never load a controller into the agent context. Supplied scripts and named recipes are separate manual modes.

Use metres, degrees, and zero-based frames at 30 fps. World Y points up. Initially, Z points forward and X points to the character's left. See [joint names](../kinepatch/program.py).

## Tensor mode

Automatic runs and `--program FILE --tensor` support time-wise PyTorch expressions, simple functions with a final return, and bounded loops. Each value is scalar or broadcasts to batch × frames. The [interface](../kinepatch/agent.py) lists the operators. Fractional retiming interpolates rotations on SO(3) and rebuilds joints by forward kinematics. Legacy programs without `--tensor` round to the nearest frame.

The interpreter reads an allowlisted syntax tree and limits loop lengths, expression counts, scalar magnitudes, program size and run time. It does not execute arbitrary Python or expose tensor methods, imports, or files. The child process is a resource boundary, not an OS security sandbox.

Use `smooth(track, sigma_frames)` to filter a time signal. Use `plant(joint, start, stop)` after other edits for a hand or foot meant to stay fixed in world space. It anchors the joint at its median position in the half-open interval, preserves the original bend plane and eases the constraint at each boundary. Both operations require tensor mode.

## Local example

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

Use one assignment or call per line. Quote joint names and axes. End the script with a standalone command. The tensor interpreter also accepts known joint identifiers, an explicit leading `t` in `curve`, and a final return of a motion command. It rejects imports and arbitrary function calls.

- `t`, `last`, `u` and `pi` give frame index, final index, normalized time and π.
- `sin` and `cos` take radians. Other functions include `abs`, `minimum`, `maximum` and `clip`.
- `ramp(start,end)` eases from 0 to 1. `pulse(center,width)` gives a Gaussian pulse. `curve(t0,y0,t1,y1,...)` interpolates increasing scalar keys using PCHIP.
- `pos(joint,axis)` reads a world coordinate. `peak(track)` finds the maximum frame per sample. `at(track,frame)` reads the nearest frame.

## Checks

Each `--tests` entry specifies a joint, reference joint or `World`, axis, statistic, lower and upper bounds, and a half-open frame range. This example checks for two left-hand raises.

```json
[["LeftHand","Hips","y","peaks",2,2,0,120]]
```

Use `min`, `max`, `mean` or `range` for distances in metres. For `peaks` and `valleys`, specify integer event counts in the selected window. Use the full frame range to count across the entire clip. Extremum detection requires 9 cm prominence and seven frames between peaks. Programs without task checks retain general motion diagnostics for review.
