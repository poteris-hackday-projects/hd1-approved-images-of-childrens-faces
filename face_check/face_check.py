"""Check whether an image has a visible face: a face whose nose, or both eyes, can be seen.

Every face in the image is found and checked; the image passes when at least one does.

Everything runs locally on CPU. Three models are used:

* MediaPipe Face Landmarker: finds the face and places 478 landmarks. It predicts the
  whole face shape even where the face is covered, so its eye and nose contours say
  where each feature should be.
* FaceOcc (mertakin/FaceOcc): a mask of the face pixels that are actually visible
  (not covered by hands, hair, objects, or cut off by the frame).
* Face parsing (jonathandinu/face-parsing): labels each pixel as eye, brow, nose, lip...
  It confirms that a feature looks like itself where MediaPipe expects it.

OpenCV's YuNet detector is a second face finder: it finds faces MediaPipe misses, and for
side-on faces, where MediaPipe can't place landmarks, its own 5 points are used instead.

Usage:
    uv run face_check.py IMAGE [IMAGE ...] [--json] [--debug-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

# Photos are local and trusted; allow very large camera images.
Image.MAX_IMAGE_PIXELS = None
MAX_SIDE = 3000  # downscale bigger photos on load (faster, no loss for this task)
SUPPORTED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


class ImageValidationError(OSError):
    """A readable upload-validation error, handled by analyse like other read errors."""

# Quieten MediaPipe/TFLite start-up logging.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

CACHE_DIR = Path.home() / ".cache" / "face_check"
MEDIAPIPE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
FACEOCC_REPO = "mertakin/FaceOcc"
PARSING_REPO = "jonathandinu/face-parsing"

MAX_FACES = 20  # most faces looked for in one image
CROP_SIZE = 512  # working resolution for the face crop
CROP_MARGIN = 1.8  # crop side = this x the larger side of the face outline

# MediaPipe Face Mesh indices. "right"/"left" are the child's own right/left.
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
             400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
             54, 103, 67, 109]
# The face counts as visible when the nose is visible, or both eyes are.
FEATURES = {
    "right_eye": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    "left_eye": [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
    "nose": [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327, 129, 358, 48, 278, 64, 294, 240, 460],
}
# Which face-parsing labels count as "this feature is showing".
PARSING_CLASSES = {
    "right_eye": {"l_eye", "r_eye", "eye_g"},
    "left_eye": {"l_eye", "r_eye", "eye_g"},
    "nose": {"nose"},
}
# Thin features get their region grown a little so a few pixels of offset don't matter.
FEATURE_DILATE = {"right_eye": 5, "left_eye": 5, "nose": 0}

# A feature is "visible" when at least this share of its area is unoccluded face (FaceOcc)
# and the parser finds the feature's own label over at least this share of its area.
MIN_UNOCCLUDED = 0.6
MIN_PARSED = 0.05
# Eye openness (lid gap / eye width) below which an unoccluded eye is reported "closed".
EYE_CLOSED_RATIO = 0.12
# A shut eye is eyelid skin: at least this share of the eye area must be labelled skin by the
# parser, so that hair or a hat mistaken for a face isn't read as a face with closed eyes.
CLOSED_EYE_MIN_SKIN = 0.5
EYE_LIDS = {"right_eye": (159, 145, 33, 133), "left_eye": (386, 374, 362, 263)}

# Fallback when MediaPipe can't place landmarks (e.g. a face seen side-on): YuNet's own 5
# points (eyes, nose tip, mouth corners) are used instead, with a circle round each point
# (radius = this share of the face box width). The points are rougher, so: the nose circle
# needs less of its area uncovered (at a profile's edge part of it is background), and no
# eye is reported "closed" (the points are too rough to tell a shut eye from a miss).
YUNET_RADIUS = {"right_eye": 0.09, "left_eye": 0.09, "nose": 0.12}
YUNET_POINT = {"right_eye": 0, "left_eye": 1, "nose": 2}
YUNET_MIN_UNOCCLUDED = 0.4
# On a profile YuNet puts both eye points on the one visible eye. Eye points closer than
# this share of the face box width (frontal faces measure 0.34-0.50, profiles 0.05-0.20)
# are treated as one eye, so "both eyes visible" can't come from a profile.
YUNET_PROFILE_EYE_GAP = 0.25
# YuNet's nose point can miss a profile's nose (it can land just off the face), so a nose
# also counts as visible when the parser's nose pixels cover at least this share of the face
# box and at least MIN_UNOCCLUDED of those pixels are uncovered (FaceOcc).
YUNET_NOSE_MIN_SHARE = 0.01

# FaceOcc alignment template: 5 points (eye centres, nose tip, mouth corners) of the 3D
# mean face used by FaceOcc's face_align/align.py, in image-left to image-right order.
FACEOCC_LM3D = np.array([
    [-0.311487, 0.290361, 0.13378],
    [0.309799, 0.28972, 0.131795],
    [0.003253, -0.046179, 0.552442],
    [-0.252169, -0.381339, 0.224057],
    [0.248466, -0.381282, 0.222358],
])
FACEOCC_SIZE = 256


@dataclass
class FeatureResult:
    visible: bool
    unoccluded_fraction: float  # FaceOcc: share of the feature's area that is visible face
    parsed_fraction: float  # face parsing: share of the area labelled as this feature
    closed: bool | None = None  # eyes only: not covered, but shut


@dataclass
class FaceResult:
    box: list[int]  # x, y, width, height in the original image's pixels
    landmark_source: str  # "mediapipe", or "yunet" (rougher fallback)
    face_visible: bool = False  # nose visible, or both eyes visible
    features: dict[str, FeatureResult] = field(default_factory=dict)


@dataclass
class ImageResult:
    image: str
    error: str | None = None
    face_visible: bool = False  # the yes/no answer: at least one face is visible
    faces_found: int = 0
    faces: list[FaceResult] = field(default_factory=list)


@dataclass
class Face:
    """A face found in the (loaded) image, before it is checked."""
    source: str  # "mediapipe": data is 478 x 2 landmarks; "yunet": [x, y, w, h, 5 x 2 points]
    data: np.ndarray

    @property
    def box(self) -> tuple[float, float, float, float]:
        """x0, y0, x1, y1"""
        if self.source == "mediapipe":
            (x0, y0), (x1, y1) = self.data[FACE_OVAL].min(0), self.data[FACE_OVAL].max(0)
            return x0, y0, x1, y1
        x, y, w, h = self.data[:4]
        return x, y, x + w, y + h

    def contains(self, x: float, y: float) -> bool:
        x0, y0, x1, y1 = self.box
        return x0 <= x <= x1 and y0 <= y <= y1

    @property
    def centre(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.box
        return (x0 + x1) / 2, (y0 + y1) / 2


# --------------------------------------------------------------------------- models


def _download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {url} ...", file=sys.stderr)
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    return dest


class Models:
    def __init__(self) -> None:
        import mediapipe as mp
        import segmentation_models_pytorch as smp
        import torch
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        self.torch = torch
        self.mp = mp

        task = _download(MEDIAPIPE_MODEL_URL, CACHE_DIR / "face_landmarker.task")
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(task)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=MAX_FACES,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
        )
        self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
        self.yunet = cv2.FaceDetectorYN.create(
            str(_download(YUNET_MODEL_URL, CACHE_DIR / "face_detection_yunet.onnx")), "",
            (320, 320), score_threshold=0.5)

        self.faceocc = smp.Unet(encoder_name="resnet18", encoder_weights=None,
                                in_channels=3, classes=1)
        self.faceocc.load_state_dict(load_file(hf_hub_download(FACEOCC_REPO, "model.safetensors")),
                                     strict=True)
        self.faceocc.eval()

        self.parser_proc = SegformerImageProcessor.from_pretrained(PARSING_REPO)
        self.parser = SegformerForSemanticSegmentation.from_pretrained(PARSING_REPO).eval()
        self.label2id = self.parser.config.label2id

    # Face finding ---------------------------------------------------------------
    def find_faces(self, rgb: np.ndarray) -> list[Face]:
        """Every face in the image.

        MediaPipe's own detector misses small, side-on and heavily covered faces, so YuNet
        also looks. For a face only YuNet found, MediaPipe's landmarker is tried on a crop
        around it (it copes once given the face), and YuNet's own 5 points are used if
        that fails too. A face whose centre falls inside one already found is the same face.
        """
        faces: list[Face] = []

        def add(face: Face) -> None:
            if not any(f.contains(*face.centre) for f in faces):
                faces.append(face)

        # 1. MediaPipe on the whole image.
        for lm in self.landmarks(rgb):
            add(Face("mediapipe", lm))

        # 2. YuNet; MediaPipe on a crop round each face it alone found.
        h, w = rgb.shape[:2]
        scale = min(1.0, 1280 / max(h, w))
        small = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        self.yunet.setInputSize((small.shape[1], small.shape[0]))
        _, dets = self.yunet.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        dets = [] if dets is None else [d[:14] / scale for d in dets[np.argsort(-dets[:, -1])]]
        for det in dets:
            yunet_face = Face("yunet", det)
            if any(f.contains(*yunet_face.centre) for f in faces):
                continue
            x, y, bw, bh = det[:4]
            lm = self._landmarks_in_box(rgb, x + bw / 2, y + bh / 2, max(bw, bh) * 2.2)
            # Keep MediaPipe's face only if it is this face, not a neighbour in the crop:
            # one face's box must hold the other's centre.
            if lm is not None and _same_face(yunet_face, Face("mediapipe", lm)):
                add(Face("mediapipe", lm))
            else:
                add(yunet_face)

        # 3. Overlapping tiles (help when a face is small in a large photo), when nothing
        #    was found or some face has only YuNet's rough points. A tile face replaces a
        #    YuNet face it matches; new faces are added only when nothing else was found,
        #    so tiles don't add stray faces (e.g. prints on clothes) to other photos.
        if not faces or any(f.source == "yunet" for f in faces):
            add_new = not faces
            for n in (2, 3):
                side = max(h, w) / n * 1.5
                for cy in np.linspace(side / 2, max(h - side / 2, side / 2), n):
                    for cx in np.linspace(side / 2, max(w - side / 2, side / 2), n):
                        for lm in self._all_landmarks_in_box(rgb, cx, cy, side):
                            tile_face = Face("mediapipe", lm)
                            match = next((i for i, f in enumerate(faces) if f.source == "yunet"
                                          and _same_face(f, tile_face)), None)
                            if match is not None:
                                faces[match] = tile_face
                            elif add_new:
                                add(tile_face)
        return faces

    def _box_transform(self, cx, cy, side, size=640):
        s = size / side
        return np.array([[s, 0, size / 2 - s * cx], [0, s, size / 2 - s * cy]])

    def _all_landmarks_in_box(self, rgb, cx, cy, side) -> list[np.ndarray]:
        m = self._box_transform(cx, cy, side)
        crop = cv2.warpAffine(rgb, m, (640, 640), flags=cv2.INTER_AREA if m[0, 0] < 1 else
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return [(lm - m[:, 2]) / m[0, 0] for lm in self.landmarks(crop)]  # photo coordinates

    def _landmarks_in_box(self, rgb, cx, cy, side) -> np.ndarray | None:
        """The face nearest the centre of the box, if any."""
        return _nearest(self._all_landmarks_in_box(rgb, cx, cy, side), cx, cy)

    # MediaPipe ------------------------------------------------------------------
    def landmarks(self, rgb: np.ndarray) -> list[np.ndarray]:
        """478 x 2 pixel coordinates for each face found (possibly none)."""
        result = self.landmarker.detect(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        h, w = rgb.shape[:2]
        return [np.array([[p.x * w, p.y * h] for p in face], dtype=np.float64)
                for face in result.face_landmarks]

    # FaceOcc --------------------------------------------------------------------
    def visible_face_prob(self, rgb: np.ndarray, five: np.ndarray) -> np.ndarray:
        """Per-pixel probability (same size as rgb) that the pixel is visible face.

        five: eye centres, nose tip and mouth corners, image-left before image-right.
        """
        aligned, mat = _faceocc_align(rgb, five)
        x = self.torch.from_numpy(aligned).float().div(255).permute(2, 0, 1)[None]
        mean = self.torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = self.torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        with self.torch.inference_mode():
            prob = self.torch.sigmoid(self.faceocc((x - mean) / std))[0, 0].numpy()
        h, w = rgb.shape[:2]
        return cv2.warpAffine(prob, mat, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # Face parsing ---------------------------------------------------------------
    def parse(self, rgb: np.ndarray) -> np.ndarray:
        """Per-pixel class id (same size as rgb)."""
        inputs = self.parser_proc(images=Image.fromarray(rgb), return_tensors="pt")
        with self.torch.inference_mode():
            logits = self.parser(**inputs).logits
        logits = self.torch.nn.functional.interpolate(logits, size=rgb.shape[:2], mode="bilinear",
                                                      align_corners=False)
        return logits.argmax(1)[0].numpy()

    def class_mask(self, parsed: np.ndarray, names: set[str]) -> np.ndarray:
        return np.isin(parsed, [self.label2id[n] for n in names])


def _faceocc_align(rgb: np.ndarray, five: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reproduces FaceOcc's face_align/align.py (POS + process_img) for one image."""
    h0, w0 = rgb.shape[:2]
    xp = np.stack([five[:, 0], h0 - 1 - five[:, 1]], axis=1)
    n = len(xp)
    a = np.zeros((2 * n, 8))
    x = np.concatenate([FACEOCC_LM3D, np.ones((n, 1))], axis=1)
    a[0::2, 0:4] = x
    a[1::2, 4:] = x
    k = np.linalg.lstsq(a, xp.reshape(-1, 1), rcond=None)[0]
    s = (np.linalg.norm(k[0:3]) + np.linalg.norm(k[4:7])) / 2
    tx, ty = k[3, 0], k[7, 0]

    size = FACEOCC_SIZE
    scale = 116.0 / s
    dx = -(tx * scale - size / 2)
    dy = -((h0 - ty) * scale - size / 2)
    mat = np.array([[scale, 0, dx], [0, scale, dy]])

    corners = (np.array([[0, 0, 1], [w0 - 1, h0 - 1, 1]]) @ mat.T).astype(np.int32)
    left, top = max(corners[0, 0], 0), max(corners[0, 1], 0)
    right, bottom = min(corners[1, 0], size - 1), min(corners[1, 1], size - 1)
    pad = np.zeros((size, size, 3), np.float32)
    pad[:top], pad[bottom:], pad[:, :left], pad[:, right:] = 1, 1, 1, 1
    img = cv2.warpAffine(rgb, mat, (size, size), borderMode=cv2.BORDER_REFLECT_101)
    img = img.astype(np.float32) * (1 - pad) + cv2.blur(img, (10, 10)).astype(np.float32) * pad
    return img.astype(np.uint8), mat


# --------------------------------------------------------------------------- analysis


def _load_rgb(path: Path) -> tuple[np.ndarray, float]:
    """The image as RGB, at most MAX_SIDE pixels, and the factor it was shrunk by."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        full_width = im.width
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        return np.array(im), im.width / full_width


def _same_face(a: Face, b: Face) -> bool:
    return a.contains(*b.centre) or b.contains(*a.centre)


def _nearest(lms: list[np.ndarray], cx: float, cy: float) -> np.ndarray | None:
    """Of several faces' landmarks, the face whose centre is nearest (cx, cy)."""
    if not lms:
        return None
    return min(lms, key=lambda lm: np.hypot(*(np.array(Face("mediapipe", lm).centre) - (cx, cy))))


def _five_points(lm: np.ndarray) -> np.ndarray:
    """MediaPipe landmarks -> eye centres, nose tip, mouth corners (image-left first)."""
    return np.stack([lm[[33, 133]].mean(0), lm[[362, 263]].mean(0), lm[1], lm[61], lm[291]])


def _face_crop(rgb: np.ndarray, x0, y0, x1, y1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Square crop around a face box, resized to CROP_SIZE. Returns (crop, in_image, M)."""
    side = max(x1 - x0, y1 - y0) * CROP_MARGIN
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = CROP_SIZE / side
    m = np.array([[s, 0, CROP_SIZE / 2 - s * cx], [0, s, CROP_SIZE / 2 - s * cy]])
    crop = cv2.warpAffine(rgb, m, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_AREA
                          if s < 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    # Pixels of the crop that come from inside the photo (a face cut off by the frame
    # is not visible there).
    h, w = rgb.shape[:2]
    in_image = cv2.warpAffine(np.ones((h, w), np.uint8), m, (CROP_SIZE, CROP_SIZE),
                              flags=cv2.INTER_NEAREST, borderValue=0).astype(bool)
    return crop, in_image, m


def _polygon_mask(points: np.ndarray, dilate: int = 0) -> np.ndarray:
    mask = np.zeros((CROP_SIZE, CROP_SIZE), np.uint8)
    hull = cv2.convexHull(np.round(points).astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 1)
    if dilate:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                          (2 * dilate + 1, 2 * dilate + 1)))
    return mask.astype(bool)


def analyse(models: Models, path: Path, debug_dir: Path | None = None) -> ImageResult:
    try:
        rgb, scale = _load_rgb(path)
    except OSError as e:
        return ImageResult(image=str(path), error=str(e))

    result = ImageResult(image=str(path))
    for i, face in enumerate(models.find_faces(rgb), 1):
        debug_out = debug_dir / f"{path.stem}_face{i}_debug.jpg" if debug_dir else None
        result.faces.append(analyse_face(models, rgb, face, scale, debug_out))
    result.faces_found = len(result.faces)
    result.face_visible = any(f.face_visible for f in result.faces)

    if debug_dir is not None:
        _save_overview(debug_dir / f"{path.stem}_debug.jpg", rgb, scale, result)
    return result


def analyse_face(models: Models, rgb: np.ndarray, face: Face, scale: float,
                 debug_out: Path | None = None) -> FaceResult:
    x0, y0, x1, y1 = face.box
    crop, in_image, m = _face_crop(rgb, x0, y0, x1, y1)

    def to_crop(points):
        return points @ m[:, :2].T + m[:, 2]

    if face.source == "mediapipe":
        lm = to_crop(face.data)
        # Re-run MediaPipe on the crop: it is more precise on a centred, larger face. The
        # crop is centred on this face, so take the face nearest the centre.
        lm_crop = _nearest(models.landmarks(crop), CROP_SIZE / 2, CROP_SIZE / 2)
        if lm_crop is not None and _same_face(Face("mediapipe", lm), Face("mediapipe", lm_crop)):
            lm = lm_crop
        five = _five_points(lm)
        regions = {name: _polygon_mask(lm[idx], FEATURE_DILATE[name])
                   for name, idx in FEATURES.items()}
    else:
        lm = None
        # YuNet order: eyes, nose tip, mouth corners; the child's right eye (image-left)
        # first. Swap if a turned head put them the other way round.
        five = to_crop(face.data[4:14].reshape(5, 2))
        if five[0, 0] > five[1, 0]:
            five = five[[1, 0, 2, 4, 3]]
        r_px = (x1 - x0) * m[0, 0]
        regions = {}
        for name, i in YUNET_POINT.items():
            mask = np.zeros((CROP_SIZE, CROP_SIZE), np.uint8)
            cv2.circle(mask, tuple(int(v) for v in np.round(five[i])),
                       max(2, round(YUNET_RADIUS[name] * r_px)), 1, -1)
            regions[name] = mask.astype(bool)

    visible = (models.visible_face_prob(crop, five) >= 0.5) & in_image
    parsed = models.parse(crop)
    box = [round(v / scale) for v in (x0, y0, x1 - x0, y1 - y0)]
    result = FaceResult(box=box, landmark_source=face.source)
    min_unoccluded = MIN_UNOCCLUDED if face.source == "mediapipe" else YUNET_MIN_UNOCCLUDED

    for name, region in regions.items():
        area = region.sum()
        if area == 0:  # feature collapsed to nothing, e.g. far side of a profile
            result.features[name] = FeatureResult(False, 0.0, 0.0)
            continue
        unoccluded = float((visible & region).sum() / area)
        own_label = models.class_mask(parsed, PARSING_CLASSES[name]) & in_image
        parsed_frac = float((own_label & region).sum() / area)
        f = FeatureResult(
            visible=unoccluded >= min_unoccluded and parsed_frac >= MIN_PARSED,
            unoccluded_fraction=round(unoccluded, 2),
            parsed_fraction=round(parsed_frac, 2),
        )
        if name in EYE_LIDS and lm is not None:
            top, bottom, corner_a, corner_b = EYE_LIDS[name]
            openness = (np.linalg.norm(lm[top] - lm[bottom])
                        / max(np.linalg.norm(lm[corner_a] - lm[corner_b]), 1e-6))
            # An uncovered eye area with no "eye" pixels but eyelid skin is a shut (or
            # squeezed) eye: the parser doesn't label eyelids as eye.
            skin = float((models.class_mask(parsed, {"skin"}) & region).sum() / area)
            f.closed = bool(unoccluded >= MIN_UNOCCLUDED and skin >= CLOSED_EYE_MIN_SKIN
                            and (openness < EYE_CLOSED_RATIO or parsed_frac < MIN_PARSED))
            if f.closed:
                f.visible = True
        result.features[name] = f
    feats = result.features
    if face.source == "yunet":
        if np.linalg.norm(face.data[4:6] - face.data[6:8]) < YUNET_PROFILE_EYE_GAP * (x1 - x0):
            feats["left_eye"].visible = False  # only one eye can be showing (see above)
        if not feats["nose"].visible:  # look for the nose anywhere in the face box
            (bx0, by0), (bx1, by1) = np.round(to_crop(np.array([[x0, y0], [x1, y1]]))).astype(int)
            box = np.zeros((CROP_SIZE, CROP_SIZE), bool)
            box[max(by0, 0):by1, max(bx0, 0):bx1] = True
            nose = models.class_mask(parsed, PARSING_CLASSES["nose"]) & in_image & box
            if (nose.sum() >= YUNET_NOSE_MIN_SHARE * box.sum()
                    and (nose & visible).sum() >= MIN_UNOCCLUDED * nose.sum()):
                feats["nose"].visible = True
    result.face_visible = feats["nose"].visible or (
        feats["right_eye"].visible and feats["left_eye"].visible)

    if debug_out is not None:
        if lm is not None:
            face_mask = _polygon_mask(lm[FACE_OVAL])
        else:
            face_mask = np.zeros((CROP_SIZE, CROP_SIZE), bool)
            (bx0, by0), (bx1, by1) = np.round(to_crop(np.array([[x0, y0], [x1, y1]]))).astype(int)
            face_mask[max(by0, 0):by1, max(bx0, 0):bx1] = True
        _save_debug(debug_out, crop, face_mask, visible, regions, result)
    return result


def _save_debug(out: Path, crop: np.ndarray, face: np.ndarray, visible: np.ndarray,
                regions: dict[str, np.ndarray], result: FaceResult) -> None:
    img = crop.astype(np.float32)
    green = visible & face
    red = face & ~visible
    img[green] = img[green] * 0.6 + np.array([0, 255, 0]) * 0.4
    img[red] = img[red] * 0.4 + np.array([255, 0, 0]) * 0.6
    img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR)
    for name, region in regions.items():
        contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        colour = (0, 255, 0) if result.features[name].visible else (0, 0, 255)
        cv2.drawContours(img, contours, -1, colour, 1)
    cv2.putText(img, "face visible: " + ("YES" if result.face_visible else "NO"), (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)


def _save_overview(out: Path, rgb: np.ndarray, scale: float, result: ImageResult) -> None:
    """The whole image with each face's box: green = visible face, red = not."""
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    thick = max(2, round(max(img.shape[:2]) / 400))
    for i, f in enumerate(result.faces, 1):
        x, y, w, h = (round(v * scale) for v in f.box)
        colour = (0, 200, 0) if f.face_visible else (0, 0, 255)
        cv2.rectangle(img, (x, y), (x + w, y + h), colour, thick)
        cv2.putText(img, str(i), (x, max(y - 2 * thick, 10 * thick)), cv2.FONT_HERSHEY_SIMPLEX,
                    thick / 2, colour, thick)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)


# --------------------------------------------------------------------------- CLI


def _print_human(r: ImageResult) -> None:
    print(f"\n{r.image}")
    n_visible = sum(f.face_visible for f in r.faces)
    print(f"  Visible face in image: {'YES' if r.face_visible else 'NO'}"
          f"  ({n_visible} of {r.faces_found} faces visible)")
    if r.error:
        print(f"  Could not read image: {r.error}")
        return
    if not r.faces:
        print("  No face found (faces may be fully covered or turned away).")
        return
    for i, face in enumerate(r.faces, 1):
        print(f"  Face {i} at x,y,w,h={face.box} ({face.landmark_source}): "
              f"{'visible' if face.face_visible else 'not visible'}")
        for name, f in face.features.items():
            mark = ("closed  " if f.closed else "visible ") if f.visible else "HIDDEN  "
            print(f"    {name:<10} {mark} unoccluded {f.unoccluded_fraction:>4.0%}  "
                  f"parsed {f.parsed_fraction:>4.0%}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    ap.add_argument("--debug-dir", type=Path,
                    help="save overlays: one per image (face boxes, green = visible) and one per "
                         "face (green = uncovered skin, red = covered)")
    args = ap.parse_args()

    models = Models()
    results = []
    try:
        for path in args.images:
            r = analyse(models, path.resolve(), args.debug_dir)
            results.append(r)
            if not args.json:
                _print_human(r)
    finally:
        models.landmarker.close()
    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))


if __name__ == "__main__":
    main()
