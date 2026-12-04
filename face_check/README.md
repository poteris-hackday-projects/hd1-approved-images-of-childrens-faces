# face_check

Given a photo with one face, answers yes or no: is the face visible? It is when the nose is visible, or both eyes are. Everything runs locally on CPU; no image leaves the machine.

```sh
cd face_check
uv run face_check.py photo.jpg [more.jpg ...]          # readable report
uv run face_check.py photo.jpg --json                  # machine-readable
uv run face_check.py photo.jpg --debug-dir out/        # overlay: green = uncovered, red = covered
```

The first run downloads the models (about 400 MB in total) into `~/.cache/huggingface` and
`~/.cache/face_check`. After that, a photo takes about 1 to 2 seconds.

## How it works

| Step | Model | Role |
| --- | --- | --- |
| Find the face, 478 landmarks | MediaPipe Face Landmarker | Predicts the whole face shape even under occlusion, so it says where each eye and the nose *should* be |
| Backup face finder | OpenCV YuNet | Finds faces MediaPipe misses; for side-on faces its own 5 points (eyes, nose tip, mouth corners) replace MediaPipe's landmarks |
| Visible face pixels | [mertakin/FaceOcc](https://huggingface.co/mertakin/FaceOcc) | Mask of face skin that is not covered (hands, hair, objects, image edge) |
| Feature labels | [jonathandinu/face-parsing](https://huggingface.co/jonathandinu/face-parsing) | Confirms an eye or the nose is actually showing where expected |

- **The answer** (`face_visible`) is yes when the nose is visible, or both eyes are visible.
  One eye alone, without the nose, is no. No face found means no.
- **A feature is visible** when ≥ 60% of its area is uncovered (FaceOcc) and ≥ 5% is labelled
  as that feature by the parser. An uncovered eye with no eye pixels is reported as **closed**;
  a closed eye counts as visible (its `closed` flag is set in the JSON).
- "right"/"left" are the child's own right and left.
- **Side-on faces:** MediaPipe can't place landmarks on a profile. When YuNet still finds a
  face, the script falls back to YuNet's own 5 points (`"landmark_source": "yunet"` in the
  JSON): a circle round each eye and the nose tip is checked instead. These points are
  rougher, so the nose needs only 40% of its circle uncovered, no eye is reported as closed,
  and when the two eye points sit close together (a profile) only one eye can count.

Thresholds are constants at the top of `face_check.py`.

## Known limits

- A face that is fully covered or turned away gives "No face found".
- The side-on fallback can miss a nose that is showing: on a profile with glasses
  (`image_many_1`) YuNet's nose point landed on the cheek.
- FaceOcc can treat face paint, heavy shadow or blur in front of the face as covering.
- In a three-quarter view the far eye can be reported as "closed" (so visible) when it is
  mostly turned away.
- Only one face per photo is checked.

## Files

| File | What it is |
| --- | --- |
| `face_check.py` | The script |
| `verified_visible_face.json` | Hand labels (yes/no) for `test_images/single_face` |
| `results.json` | Full script output for `test_images/single_face` and `test_images/many_face` |
| `results_single_face_simple.json` | Image name → yes/no for `test_images/single_face` |

To regenerate the results, run the script with `--json` over each folder.

## Accuracy

On `test_images/single_face` the script matches 18 of the 19 hand labels (`image_solo_14` is
unlabelled). The miss is `image_solo_7`, a face behind blurry leaves, where neither model sees
the eyes or nose. The thresholds were tuned on these same photos, so expect lower accuracy on
new ones; label a fresh batch to get a fair measure.

`ototadana/occlusion-aware-face-segmentation` was not used: it needs mmsegmentation/mmcv,
which is hard to install on current Python without a GPU, and FaceOcc covers the same job.
