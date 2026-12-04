# face_check

Given a photo, answers yes or no: does it have a visible face? Every face in the photo is
found and checked; a face is visible when its nose is visible, or both its eyes are, and the
photo is a yes when at least one face is visible. Everything runs locally on CPU; no image
leaves the machine.

It is meant to help a person review photos, not to decide alone: see [Accuracy](#accuracy).

```sh
cd face_check
uv run face_check.py photo.jpg [more.jpg ...]          # readable report
uv run face_check.py photo.jpg --json                  # machine-readable
uv run face_check.py photo.jpg --debug-dir out/        # overlays (see below)
```

The first run downloads the models (about 75 MB in total) into `~/.cache/huggingface` and
`~/.cache/face_check`. After that, a photo takes about 1 to 2 seconds, plus about 1 second
per extra face.

`--debug-dir` saves, per photo, `<name>_debug.jpg` (the whole photo with a numbered box per
face: green = visible, red = not) and `<name>_face<N>_debug.jpg` per face (green = uncovered
face, red = covered, with the eye and nose regions outlined).

JSON output, one object per photo:

```json
{
  "image": "test_images/many_face/image_many_4.jpg",
  "error": null,
  "face_visible": true,
  "faces_found": 5,
  "faces": [
    {
      "box": [3583, 1436, 326, 380],
      "landmark_source": "mediapipe",
      "face_visible": true,
      "features": {
        "right_eye": {"visible": true, "unoccluded_fraction": 1.0, "face_fraction": 1.0},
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
| Face skin | MediaPipe selfie multiclass segmenter | Labels each pixel background, hair, body skin, face skin, clothes or other; confirms there is face where an eye or the nose should be (a hand is body skin, not face) |

- **Finding faces:** MediaPipe looks at the whole photo, then YuNet does. For each face only
  YuNet found, MediaPipe is tried on a crop around it. If nothing was found, or some face
  still has only YuNet's points, MediaPipe also looks at overlapping tiles of the photo
  (this finds small faces). A face whose centre lies inside another face's box is the same face.
- **A feature is visible** when ≥ 60% of its area is uncovered (FaceOcc) and ≥ 30% is
  labelled face skin by the segmenter. Open and shut eyes are both face skin, so a shut eye
  counts as visible.
- **A face is visible** (`faces[].face_visible`) when its nose is visible, or both its eyes
  are. One eye alone, without the nose, is not.
- **The photo's answer** (`face_visible`) is yes when at least one face is visible. No face
  found means no. Every face counts, however small or far in the background, and adults
  count too (the script can't tell a child from an adult).
- "right"/"left" are the child's own right and left.
- **Side-on faces:** MediaPipe can't place landmarks on a profile. When YuNet still finds a
  face, the script falls back to YuNet's own 5 points (`"landmark_source": "yunet"` in the
  JSON): a circle round each eye and the nose tip is checked instead. These points are
  rougher, so the nose needs only 40% of its circle uncovered, and when the two eye points
  sit close together (a profile) only one eye can count.

Thresholds are constants at the top of `face_check.py`.

## Licences

The charity will use this to help review real photos. That is not research or evaluation,
so every model must allow that use.

| Model | Licence of the model | Training data |
| --- | --- | --- |
| MediaPipe Face Landmarker | Apache 2.0 (model card) | Google's own |
| MediaPipe selfie multiclass segmenter | Apache 2.0 (model card) | Google's own |
| FaceOcc | MIT | Includes CelebAMask-HQ (non-commercial research only) |
| OpenCV YuNet | MIT | WIDER FACE (non-commercial research only) |

The Python packages (PyTorch, segmentation-models-pytorch, OpenCV, MediaPipe, NumPy, Pillow)
are BSD, Apache 2.0 or MIT.

FaceOcc and YuNet are released under MIT, but were trained on datasets licensed for
non-commercial research only. Whether a dataset's terms carry over to a model trained on it
is not settled; the charity has chosen to accept this. Using only the MediaPipe models avoids
it, but in testing that scored 31 of 39 instead of 36.

`jonathandinu/face-parsing`, used before, was removed: its licence (from NVIDIA's SegFormer
and CelebAMask-HQ) allows only "research or evaluation purposes", which rules out reviewing
real photos. `ototadana/occlusion-aware-face-segmentation` was never used: it needs
mmsegmentation/mmcv, which is hard to install without a GPU.

This is not legal advice; the charity should confirm before relying on it.

## Known limits

- A face that is fully covered or turned away gives "No face found".
- FaceOcc does badly on blurry faces: it can mark a clearly visible nose as covered.
- FaceOcc can treat face paint, heavy shadow or blur in front of the face as covering.
- On side-on faces YuNet's nose point can land just off the nose, so a visible nose is
  missed (`image_many_1`).
- Faces can be found in things that aren't faces (prints on clothes, a hat, the back of a
  head). The segmenter can call skin or a hat "face skin", so such a face can pass
  (`image_many_6`, `image_solo_14`). That holds a photo back for review rather than letting a
  face through.

## Files

| File | What it is |
| --- | --- |
| `face_check.py` | The script |
| `server.py` | Local upload server for the web page |
| `verified_visible_face_single.json` | Hand labels (yes/no) for `test_images/single_face` |
| `verified_visible_face_many.json` | Hand labels (yes/no) for `test_images/many_face` |
| `results.json` | Full script output for `test_images/single_face` and `test_images/many_face` |
| `results_single_face_simple.json` | Image name → yes/no for `test_images/single_face` |
| `results_many_face_simple.json` | Image name → yes/no for `test_images/many_face` |

To regenerate the results, run the script with `--json` over each folder.

## Accuracy

Against the hand labels the script gets 36 of 39 photos right:

| Set | Match | Misses |
| --- | --- | --- |
| `single_face` | 18 / 19 (`image_solo_14` is unlabelled) | `image_solo_7`: face behind blurry leaves, says no face visible |
| `many_face` | 18 / 20 | `image_many_1`: side-on boy's nose missed, says no face visible; `image_many_6`: back of a head with a hat passed as a face |

For child safety the dangerous mistake is "no face visible" when there is one: the photo
could go online. Two of the three misses are that kind. Keep a person approving every upload.

The thresholds were tuned on these same photos, so expect lower accuracy on new ones; label
a fresh batch to get a fair measure.
