#!/usr/bin/env python3
"""Whole-image sign classifier (no autocropper): augmentation -> SIFT -> RBF SVM.

Labels: 0 empty wall, 1 left, 2 right, 3 do not enter, 4 stop, 5 goal.

Pipeline
  1. Stratified 70/30 split of the full-resolution images.
  2. Training images only are augmented: random scale, random crop, color
     jitter (plus optional left/right mirroring with 1<->2 label swap).
  3. SIFT descriptors (grayscale) are quantized into a bag of visual words
     (MiniBatchKMeans fit on training descriptors only) so every image becomes
     a fixed-length histogram. --grid R C builds a separate histogram per
     spatial region (R x C cells) instead of one for the whole image.
  4. StandardScaler -> SVC(kernel="rbf"), optionally tuned with GroupKFold CV
     where the group is the source image, so augmented copies of one image
     never straddle a train/validation fold.

Usage:
    python sift_svm.py --no_tune            # --no_color: grayscale only; --mirror: flip left/right images
    python sift_svm.py --aug_copies 8 --clusters 150 --save model.pkl
Inference:
    from loki_sign_classifier.sift_svm import load_model, predict
    model = load_model("model.pkl"); label = predict(model, cv2.imread("x.png"))
"""
import argparse
import sys

import cv2
import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, GroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from . import color_features
from .color_features import BlockScaler, color_hist, lab_a_stretched, HIST_DIM

SIFT_MAX_SIDE = 256  # longest image side fed to SIFT
SIFT_MAX_FEATURES = 300


# ----------------------------------------------------------------- augmentation
def augment(img, rng):
    """Random scale -> random crop -> color jitter. Returns a new BGR image."""
    # scale
    s = rng.uniform(0.8, 1.2)
    out = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)

    # crop a random window covering 80-100% of each side
    h, w = out.shape[:2]
    ch, cw = int(h * rng.uniform(0.8, 1.0)), int(w * rng.uniform(0.8, 1.0))
    y0, x0 = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    out = out[y0:y0 + ch, x0:x0 + cw]

    # color jitter: mild hue/saturation shift in HSV ...
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-8, 8)) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.8, 1.2), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    # ... then brightness / contrast
    return cv2.convertScaleAbs(out, alpha=rng.uniform(0.7, 1.3), beta=rng.uniform(-25, 25))


def build_training_set(imgs, y, copies, mirror, rng):
    """Return (aug_imgs, aug_y, src_ids).

    Every original image is kept. If mirror, left/right images also get a
    flipped copy with swapped label. Each base image then gets `copies` random
    augmentations. src_ids[i] is the index of the original image the sample
    came from (used as the CV group).
    """
    base = [(im, int(l), i) for i, (im, l) in enumerate(zip(imgs, y))]
    if mirror:
        from load_dataset import FLIP_LABEL  # training-only helper, not shipped with the package
        base += [(im[:, ::-1].copy(), FLIP_LABEL[l], i) for im, l, i in list(base) if l in FLIP_LABEL]
    out_imgs, out_y, src = [], [], []
    for im, l, i in base:
        out_imgs.append(im); out_y.append(l); src.append(i)
        for _ in range(copies):
            out_imgs.append(augment(im, rng)); out_y.append(l); src.append(i)
    return out_imgs, np.array(out_y), np.array(src)


# --------------------------------------------------------------------- features
ORIENTATIONS = ("normal", "upright", "upright_dedup", "both")


def _sift_on(channel, sift, orientation="normal"):
    """Return (descriptors (n,128), positions (n,2)) with positions as (x, y) in [0, 1).

    orientation:
      normal         standard rotation-invariant SIFT
      upright        every keypoint angle forced to 0 (rotation-variant). SIFT emits
                     extra keypoints for secondary orientation peaks, so this leaves
                     exact duplicate descriptors at ~14% of the points.
      upright_dedup  like upright, but duplicate keypoints (same position and
                     scale) are dropped
      both           normal descriptors plus upright_dedup descriptors, pooled
    """
    scale = SIFT_MAX_SIDE / max(channel.shape)
    channel = cv2.resize(channel, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = channel.shape

    def pack(kps, desc):
        if desc is None or not len(kps):
            return np.empty((0, 128), np.float32), np.empty((0, 2), np.float32)
        xy = np.array([kp.pt for kp in kps], np.float32) / (w, h)
        return desc, np.clip(xy, 0, 1 - 1e-6)

    def upright_pass(dedup):
        kps = sift.detect(channel, None)
        if dedup:
            seen, uniq = set(), []
            for kp in kps:
                key = (round(kp.pt[0], 2), round(kp.pt[1], 2), round(kp.size, 2))
                if key not in seen:
                    seen.add(key)
                    uniq.append(kp)
            kps = uniq
        for kp in kps:
            kp.angle = 0.0
        return pack(*sift.compute(channel, kps))

    if orientation == "normal":
        return pack(*sift.detectAndCompute(channel, None))
    if orientation == "upright":
        return upright_pass(dedup=False)
    if orientation == "upright_dedup":
        return upright_pass(dedup=True)
    if orientation == "both":
        (d1, x1), (d2, x2) = pack(*sift.detectAndCompute(channel, None)), upright_pass(dedup=True)
        return np.vstack([d1, d2]), np.vstack([x1, x2])
    raise ValueError(f"unknown orientation {orientation!r}")


def sift_descriptors(img, sift, color=False, orientation="normal"):
    """Return (descriptors (n,128), positions (n,2)); n may be 0.

    Always uses the grayscale image. With color=True, keypoints from the
    stretched Lab 'a' channel are added, where pink signs stand out from the wall.
    """
    desc, xy = _sift_on(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), sift, orientation)
    if color:
        d2, xy2 = _sift_on(lab_a_stretched(img), sift, orientation)
        desc, xy = np.vstack([desc, d2]), np.vstack([xy, xy2])
    return desc, xy


def bovw_histograms(desc_list, xy_list, kmeans, grid=(1, 1), root=False):
    """Spatial bag of visual words.

    The image is divided into grid=(rows, cols) regions, and each region gets
    its own L1-normalized K-bin visual-word histogram (zeros if the region has
    no keypoints). Output shape (n_images, rows*cols*K), region-major. grid=(1,1)
    is the ordinary whole-image histogram. root=True takes the element-wise square
    root of each region histogram (root / Hellinger normalization), which damps
    very frequent words so rarer, more distinctive ones count for more.
    """
    rows, cols = grid
    k = kmeans.n_clusters
    H = np.zeros((len(desc_list), rows * cols, k), np.float32)
    for i, (d, xy) in enumerate(zip(desc_list, xy_list)):
        if not len(d):
            continue
        words = kmeans.predict(d)
        cell = (xy[:, 1] * rows).astype(int) * cols + (xy[:, 0] * cols).astype(int)
        np.add.at(H[i], (cell, words), 1)
        sums = H[i].sum(axis=1, keepdims=True)
        H[i] /= np.maximum(sums, 1)
    if root:
        H = np.sqrt(H)
    return H.reshape(len(desc_list), -1)


def featurize(imgs, kmeans, sift, color, grid=(1, 1), orientation="normal", root=False):
    """Spatial visual-word histograms per image, plus an HSV color histogram if color."""
    pairs = [sift_descriptors(im, sift, color, orientation) for im in imgs]
    X = bovw_histograms([d for d, _ in pairs], [xy for _, xy in pairs], kmeans, grid, root)
    if color:
        X = np.hstack([X, np.array([color_hist(im) for im in imgs])])
    return X


# ------------------------------------------------------------------ train/eval
def train(imgs, y, src, clusters, tune, seed, color, grid=(1, 1), orientation="normal", root=False):
    sift = cv2.SIFT_create(nfeatures=SIFT_MAX_FEATURES)
    pairs = [sift_descriptors(im, sift, color, orientation) for im in imgs]
    desc = [d for d, _ in pairs]
    print(f"SIFT: {np.mean([len(d) for d in desc]):.0f} descriptors/image on average, "
          f"{sum(len(d) == 0 for d in desc)} images with none")

    kmeans = MiniBatchKMeans(n_clusters=clusters, random_state=seed, n_init=3, batch_size=2048)
    kmeans.fit(np.vstack(desc))
    X = featurize(imgs, kmeans, sift, color, grid, orientation, root)

    # each spatial region is its own block so every region weighs the same
    dims = [clusters] * (grid[0] * grid[1]) + ([HIST_DIM] if color else [])
    pipe = Pipeline([("scale", BlockScaler(dims)),
                     ("svm", SVC(kernel="rbf", class_weight="balanced"))])
    if tune:
        n = len(dims)  # BlockScaler makes gamma="scale" equal 1/n
        param_grid = {"svm__C": [1, 10, 100], "svm__gamma": [0.5 / n, 1 / n, 2 / n]}
        search = GridSearchCV(pipe, param_grid, cv=GroupKFold(3), n_jobs=-1)
        search.fit(X, y, groups=src)
        print(f"best params {search.best_params_}, group-CV acc {search.best_score_:.3f}")
        pipe = search.best_estimator_
    else:
        pipe.fit(X, y)
    return {"sift_features": SIFT_MAX_FEATURES, "kmeans": kmeans, "pipeline": pipe, "color": color, "grid": tuple(grid),
            "orientation": orientation, "root": root}


def predict(model, img_or_imgs):
    """Predict label(s). Accepts one BGR image or a list of them."""
    single = isinstance(img_or_imgs, np.ndarray)
    imgs = [img_or_imgs] if single else img_or_imgs
    sift = cv2.SIFT_create(nfeatures=model["sift_features"])
    # older saved models lack the "color" / "grid" / "orientation" / "root" keys
    X = featurize(imgs, model["kmeans"], sift, model.get("color", False), model.get("grid", (1, 1)),
                  model.get("orientation", "normal"), model.get("root", False))
    pred = model["pipeline"].predict(X)
    return int(pred[0]) if single else pred


def load_model(path):
    # Models pickled by the original standalone script reference BlockScaler as
    # the top-level module "color_features"; point that name at this package.
    sys.modules.setdefault("color_features", color_features)
    return joblib.load(path)


def report(title, y_true, y_pred):
    print(f"\n=== {title}: accuracy {np.mean(y_pred == y_true):.3f} ({int(np.sum(y_pred != y_true))} errors / {len(y_true)})")
    print(classification_report(y_true, y_pred, labels=range(6), zero_division=0))
    print("confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_true, y_pred, labels=range(6)))


def main():
    p = argparse.ArgumentParser(description="SIFT + RBF-SVM classifier on whole images.")
    p.add_argument("--aug_copies", type=int, default=5, help="random augmented copies per training image")
    p.add_argument("--clusters", type=int, default=100, help="visual vocabulary size")
    p.add_argument("--grid", type=int, nargs=2, default=[2, 2], metavar=("ROWS", "COLS"),
                   help="spatial regions per image, each with its own visual-word histogram (1 1 = whole image; 2 2 won on held-out data)")
    p.add_argument("--orientation", choices=ORIENTATIONS, default="normal",
                   help="SIFT keypoint orientation: normal, upright (angle forced to 0), "
                        "upright_dedup (upright without duplicate keypoints), both (normal + upright_dedup)")
    p.add_argument("--root", action="store_true", help="square-root (Hellinger) normalize the BoW histograms")
    p.add_argument("--no_color", dest="color", action="store_false",
                   help="grayscale SIFT only (default also uses Lab-a SIFT + HSV histogram)")
    p.add_argument("--mirror", action="store_true",
                   help="add flipped left/right training images with 1<->2 label swap (off by default: it did not help)")
    p.add_argument("--no_tune", action="store_true", help="skip the C/gamma grid search")
    p.add_argument("--holdout", default="2026F_imgs", help="data/ subfolder kept out of training; '' for none")
    p.add_argument("--test_size", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save", default=None, help="path to write the trained model (joblib)")
    args = p.parse_args()

    from load_dataset import load_images  # training-only helper, not shipped with the package
    imgs, y, groups = load_images()
    hold = np.where(groups == args.holdout)[0] if args.holdout else np.array([], int)
    dev = np.setdiff1d(np.arange(len(imgs)), hold)
    tr, te = train_test_split(dev, test_size=args.test_size, random_state=args.seed, stratify=y[dev])
    assert not set(tr) & set(te) and not set(tr) & set(hold)  # no leakage

    rng = np.random.default_rng(args.seed)
    aug_imgs, aug_y, src = build_training_set([imgs[i] for i in tr], y[tr], args.aug_copies, args.mirror, rng)
    print(f"{len(tr)} train images -> {len(aug_imgs)} after augmentation; "
          f"{len(te)} in-distribution test; {len(hold)} held-out ({args.holdout or 'none'})")

    model = train(aug_imgs, aug_y, src, args.clusters, not args.no_tune, args.seed, args.color, tuple(args.grid), args.orientation, args.root)

    report("in-distribution 30% test", y[te], predict(model, [imgs[i] for i in te]))
    if len(hold):
        report(f"held-out folder {args.holdout}", y[hold], predict(model, [imgs[i] for i in hold]))

    if args.save:
        joblib.dump(model, args.save)
        print(f"saved model to {args.save}")


if __name__ == "__main__":
    main()
