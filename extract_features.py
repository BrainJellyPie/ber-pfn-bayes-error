"""Image and text features of the public datasets.

  c10_clip, c100_clip               CLIP ViT-B/32 features (test images, 3,000 training images)
  c10_rn18                          class scores of an ImageNet ResNet-18 (test images, 4,000 training images)
  c10_dino, c100_dino               DINOv2 ViT-S/14 features (test images, 4,000 training images)
  agnews                            MiniLM sentence vectors of 20,000 AG News articles
  c10_rn18_more, c100_clip_more,
  agnews_more                       features of further training examples for the comparison with classifiers
  plankton, benthic, turkey,
  micebone (also with _dino)        CLIP (DINOv2) features of images with several annotators and the annotators' votes

usage: python extract_features.py NAME[,NAME,...]
"""

import io
import json
import os
import sys
import zipfile

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image
from tokenizers import Tokenizer

import paths

IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
CLIP = ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])
# file, name of the output (None: class token of the first output), mean and standard deviation of the colors
ENCODERS = {
    "clip": ("clip_vision.onnx", "image_embeds", CLIP),
    "rn18": ("resnet18.onnx", "logits", IMAGENET),
    "dino": ("dinov2s.onnx", None, IMAGENET),
}
TRAINING_IMAGES = dict(c10_clip=3000, c100_clip=3000, c10_rn18=4000, c10_dino=4000, c100_dino=4000)
MORE_IMAGES = dict(c10_rn18_more=slice(4000, None), c100_clip_more=slice(3000, 23000))
ANNOTATED = dict(plankton="Plankton", benthic="Benthic", turkey="Turkey", micebone="MiceBone")


def image_features(images, encoder):
    """Features of a list of encoded images."""
    file, output, (mean, sd) = ENCODERS[encoder]
    session = ort.InferenceSession(os.path.join(paths.DATA, file))
    mean, sd = np.array(mean, np.float32), np.array(sd, np.float32)
    F = []
    for i in range(0, len(images), 32):
        batch = [Image.open(io.BytesIO(b)).convert("RGB") for b in images[i : i + 32]]
        batch = [np.asarray(im.resize((224, 224), Image.BICUBIC), np.float32) / 255.0 for im in batch]
        x = ((np.stack(batch) - mean) / sd).transpose(0, 3, 1, 2).astype(np.float32)
        name = output or session.get_outputs()[0].name
        f = session.run([name], {session.get_inputs()[0].name: x})[0]
        F.append((f if output else f[:, 0]).astype(np.float32))
    return np.concatenate(F)


def cifar(name, split, rows=slice(None)):
    """Encoded images and labels of CIFAR-10 or CIFAR-100."""
    dataset = "cifar10" if name.startswith("c10_") else "cifar100"
    t = pd.read_parquet(os.path.join(paths.DATA, f"{dataset}_{split}.parquet")).iloc[rows]
    labels = t["label" if "label" in t.columns else "fine_label"].to_numpy().astype(int)
    return [d["bytes"] for d in t["img"]], labels


def annotated_images(archive):
    """At most 4,000 images with at least two annotations and the votes of the annotators."""
    z = zipfile.ZipFile(os.path.join(paths.RAW, archive + ".zip"))
    count = {}
    for part in json.loads(z.read(f"{archive}/annotations.json")):
        for a in part["annotations"]:
            if a.get("class_label") is not None:
                votes = count.setdefault(a["image_path"], {})
                votes[a["class_label"]] = votes.get(a["class_label"], 0) + 1
    files = set(z.namelist())
    images = sorted(p for p, votes in count.items() if sum(votes.values()) >= 2 and p in files)
    classes = sorted({c for p in images for c in count[p]})
    images = [images[i] for i in np.sort(np.random.default_rng(0).permutation(len(images))[:4000])]
    votes = np.array([[count[p].get(c, 0) for c in classes] for p in images])
    return [z.read(p) for p in images], votes, np.array(classes)


def articles(rows):
    """Texts and labels of AG News articles in a fixed random order."""
    t = pd.read_parquet(os.path.join(paths.DATA, "agnews_train.parquet"))
    p = np.random.default_rng(0).permutation(len(t))[rows]
    return t.text.to_numpy()[p].tolist(), t.label.to_numpy()[p].astype(int)


def sentence_vectors(texts, order):
    """Mean of the MiniLM token vectors; `order` groups the texts into batches."""
    session = ort.InferenceSession(os.path.join(paths.DATA, "minilm.onnx"))
    tokenizer = Tokenizer.from_file(os.path.join(paths.DATA, "minilm_tokenizer.json"))
    tokenizer.enable_truncation(128)
    tokenizer.enable_padding(length=None)
    names = [i.name for i in session.get_inputs()]
    F = np.zeros((len(texts), 384), np.float32)
    for i in range(0, len(texts), 64):
        rows = order[i : i + 64]
        encoded = tokenizer.encode_batch([texts[j] for j in rows])
        ids = np.array([e.ids for e in encoded], np.int64)
        mask = np.array([e.attention_mask for e in encoded], np.int64)
        feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        h = session.run(None, {k: v for k, v in feed.items() if k in names})[0]
        m = mask[..., None].astype(np.float32)
        F[rows] = (h * m).sum(1) / m.sum(1)
    return F


def extract(name):
    """Arrays stored for one set of features."""
    encoder = name.split("_")[1] if "_" in name else "clip"
    if name in TRAINING_IMAGES:
        test, y_test = cifar(name, "test")
        train, y_train = cifar(name, "train", slice(TRAINING_IMAGES[name]))
        F = image_features(test + train, encoder)
        return dict(Xte=F[: len(test)], yte=y_test, Xtr=F[len(test) :], ytr=y_train)
    if name in MORE_IMAGES:
        images, y = cifar(name, "train", MORE_IMAGES[name])
        return dict(X=image_features(images, encoder), y=y)
    if name == "agnews":
        texts, y = articles(slice(20000))
        return dict(X=sentence_vectors(texts, np.arange(len(texts))), y=y)
    if name == "agnews_more":
        texts, y = articles(slice(20000, 80000))
        return dict(X=sentence_vectors(texts, np.argsort([len(t) for t in texts])), y=y)
    images, votes, classes = annotated_images(ANNOTATED[name.split("_")[0]])
    return dict(X=image_features(images, encoder), votes=votes, classes=classes)


if __name__ == "__main__":
    for name in sys.argv[1].split(","):
        np.savez(os.path.join(paths.FEATURES, name + ".npz"), **extract(name))
        print(name)
