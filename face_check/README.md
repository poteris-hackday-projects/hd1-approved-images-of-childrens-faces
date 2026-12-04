# face_check

Given a photo, answers yes or no: does it have a visible face? Every face in the photo is
found and checked; a face is visible when its nose is visible, or both its eyes are, and the
photo is a yes when at least one face is visible. Everything runs locally on CPU; no image
leaves the machine.

```sh
cd face_check
uv run face_check.py photo.jpg [more.jpg ...]          # readable report
uv run face_check.py photo.jpg --json                  # machine-readable
uv run face_check.py photo.jpg --debug-dir out/        # overlays (see below)
```

The first run downloads the models (about 400 MB in total) into `~/.cache/huggingface` and
`~/.cache/face_check`. After that, a photo takes about 1 to 2 seconds, plus about 1 second
per extra face.

`--debug-dir` saves, per photo, `<name>_debug.jpg` (the whole photo with a numbered box per
face: green = visible, red = not) and `<name>_face<N>_debug.jpg` per face (green = uncovered
face, red = covered, with the eye and nose regions outlined).

JSON output, one object per photo:

```json
{
  "image": "test_images/many_face/image_many_6.jpg",
  "error": null,
  "face_visible": true,
  "faces_found": 2,
  "faces": [
    {
      "box": [2955, 24, 162, 153],
      "landmark_source": "mediapipe",
      "face_visible": true,
      "features": {
        "right_eye": {"visible": true, "unoccluded_fraction": 0.95, "parsed_fraction": 0.0, "closed": true},
        "left_eye": {"...": "..."},
        "nose": {"...": "..."}
      }
    }
  ]
}
```

`box` is x, y, width, height in the original photo's pixels.

## How it works

| Step | Model | Role |
| --- | --- | --- |
| Find faces, 478 landmarks each | MediaPipe Face Landmarker | Predicts the whole face shape even under occlusion, so it says where each eye and the nose *should* be |
| Second face finder | OpenCV YuNet | Finds faces MediaPipe misses; for side-on faces its own 5 points (eyes, nose tip, mouth corners) replace MediaPipe's landmarks |
| Visible face pixels | [mertakin/FaceOcc](https://huggingface.co/mertakin/FaceOcc) | Mask of face skin that is not covered (hands, hair, objects, image edge) |
| Feature labels | [jonathandinu/face-parsing](https://huggingface.co/jonathandinu/face-parsing) | Confirms an eye or the nose is actually showing where expected |

- **Finding faces:** MediaPipe looks at the whole photo, then YuNet does. For each face only
  YuNet found, MediaPipe is tried on a crop around it. If nothing was found, or some face
  still has only YuNet's points, MediaPipe also looks at overlapping tiles of the photo
  (this finds small faces). A face whose centre lies inside another face's box is the same face.
- **A face is visible** (`faces[].face_visible`) when its nose is visible, or both its eyes
  are. One eye alone, without the nose, is not.
- **The photo's answer** (`face_visible`) is yes when at least one face is visible. No face
  found means no. Every face counts, however small or far in the background, and adults
  count too (the script can't tell a child from an adult).
- **A feature is visible** when ≥ 60% of its area is uncovered (FaceOcc) and ≥ 5% is labelled
  as that feature by the parser. An uncovered eye with no eye pixels, where the parser sees
  eyelid skin (≥ 50% of the eye area labelled skin), is reported as **closed**; a closed eye
  counts as visible (its `closed` flag is set in the JSON). The skin check stops hair or a hat
  mistaken for a face from passing as a face with closed eyes.
- "right"/"left" are the child's own right and left.
- **Side-on faces:** MediaPipe can't place landmarks on a profile. When YuNet still finds a
  face, the script falls back to YuNet's own 5 points (`"landmark_source": "yunet"` in the
  JSON): a circle round each eye and the nose tip is checked instead. These points are
  rougher, so the nose needs only 40% of its circle uncovered, no eye is reported as closed,
  and when the two eye points sit close together (a profile) only one eye can count. YuNet's
  nose point can land just off a profile's nose, so the nose also counts as visible when the
  parser's nose pixels cover at least 1% of the face box and at least 60% of them are uncovered.

Thresholds are constants at the top of `face_check.py`.

## Known limits

- A face that is fully covered or turned away gives "No face found".
- FaceOcc does badly on blurry faces: it can mark a clearly visible nose as covered
  (the blurry teacher in `image_many_9`).
- FaceOcc can treat face paint, heavy shadow or blur in front of the face as covering.
- In a three-quarter view the far eye can be reported as "closed" (so visible) when it is
  mostly turned away.
- Faces can be found in things that aren't faces (prints on clothes, an arm). So far these
  have all been marked not visible, so they haven't changed any answer, but one could.

## Files

| File | What it is |
| --- | --- |
| `face_check.py` | The script |
| `verified_visible_face_single.json` | Hand labels (yes/no) for `test_images/single_face` |
| `verified_visible_face_many.json` | Hand labels (yes/no) for `test_images/many_face` |
| `results.json` | Full script output for `test_images/single_face` and `test_images/many_face` |
| `results_single_face_simple.json` | Image name → yes/no for `test_images/single_face` |
| `results_many_face_simple.json` | Image name → yes/no for `test_images/many_face` |

To regenerate the results, run the script with `--json` over each folder.

## Accuracy

Against the hand labels the script gets 37 of 39 photos right:

| Set | Match | Misses |
| --- | --- | --- |
| `single_face` | 18 / 19 (`image_solo_14` is unlabelled) | `image_solo_7`: face behind blurry leaves, neither model sees the eyes or nose |
| `many_face` | 19 / 20 | `image_many_9`: FaceOcc marks the blurry teacher's nose as covered |

The thresholds were tuned on these same photos, so expect lower accuracy on new ones; label
a fresh batch to get a fair measure.

`ototadana/occlusion-aware-face-segmentation` was not used: it needs mmsegmentation/mmcv,
which is hard to install on current Python without a GPU, and FaceOcc covers the same job.
