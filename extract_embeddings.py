"""Compute frozen representations of public datasets with ONNX encoders (CPU).

CIFAR-10 / CIFAR-100 images -> CLIP ViT-B/32 image embeddings (512-d); CIFAR-10 images -> ImageNet ResNet-18
class scores (1000-d); AG News sentences -> all-MiniLM-L6-v2 mean-pooled embeddings (384-d).
Outputs float32 .npz files in <work>/emb/.

usage: python extract_embeddings.py DATA_DIR [THREADS] [JOBS]
"""
import io, os, sys, json, time, numpy as np
import pyarrow.parquet as pq
from PIL import Image
import onnxruntime as ort

PD = sys.argv[1]
OUT = os.path.join(os.path.dirname(PD), "emb"); os.makedirs(OUT, exist_ok=True)
THREADS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
WHICH = sys.argv[3].split(",") if len(sys.argv) > 3 else ["c10_clip", "c10_rn18", "c100_clip", "agnews"]
so = ort.SessionOptions(); so.intra_op_num_threads = THREADS; so.inter_op_num_threads = 1


def load_cifar(name, split, nmax=None):
    t = pq.read_table(os.path.join(PD, f"{name}_{split}.parquet")).to_pandas()
    imgcol = [c for c in t.columns if "im" in c][0]
    labcol = "label" if "label" in t.columns else "fine_label"
    if nmax:
        t = t.iloc[:nmax]
    imgs = [Image.open(io.BytesIO(d["bytes"])).convert("RGB") for d in t[imgcol]]
    return imgs, t[labcol].to_numpy().astype(int)


def prep(imgs, size, mean, std):
    a = np.stack([np.asarray(im.resize((size, size), Image.BICUBIC), np.float32) / 255.0 for im in imgs])
    a = (a - np.array(mean, np.float32)) / np.array(std, np.float32)
    return a.transpose(0, 3, 1, 2).astype(np.float32)


def run_images(sess, imgs, size, mean, std, outname, bs=32):
    inp = sess.get_inputs()[0].name
    feats = []; t0 = time.time()
    for i in range(0, len(imgs), bs):
        x = prep(imgs[i:i + bs], size, mean, std)
        o = sess.run(None, {inp: x})
        names = [q.name for q in sess.get_outputs()]
        if outname in names:
            f = o[names.index(outname)]
        else:
            f = o[names.index("last_hidden_state")][:, 0]
        feats.append(f.astype(np.float32))
        if i % 1600 == 0:
            print(f"  {i}/{len(imgs)} {time.time()-t0:.0f}s", flush=True)
    return np.concatenate(feats)


CLIP_M, CLIP_S = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
IMN_M, IMN_S = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

for job in WHICH:
    fn = os.path.join(OUT, job + ".npz")
    if os.path.exists(fn):
        print("skip", job); continue
    t0 = time.time()
    if job.startswith("c10") or job.startswith("c100"):
        name = "cifar10" if job.startswith("c10_") else "cifar100"
        imte, yte = load_cifar(name, "test"); imtr, ytr = load_cifar(name, "train", 3000 if job.endswith("clip") else 4000)
        if job.endswith("clip"):
            sess = ort.InferenceSession(os.path.join(PD, "clip_vision.onnx"), so)
            fte = run_images(sess, imte, 224, CLIP_M, CLIP_S, "image_embeds"); ftr = run_images(sess, imtr, 224, CLIP_M, CLIP_S, "image_embeds")
        elif job.endswith("rn18"):      # ImageNet ResNet-18; the ONNX export exposes only the 1000 class logits
            sess = ort.InferenceSession(os.path.join(PD, "resnet18.onnx"), so)
            fte = run_images(sess, imte, 224, IMN_M, IMN_S, "logits"); ftr = run_images(sess, imtr, 224, IMN_M, IMN_S, "logits")
        else:
            raise ValueError(job)
        np.savez(fn, Xte=fte, yte=yte, Xtr=ftr, ytr=ytr)
    elif job == "agnews":
        from tokenizers import Tokenizer
        import pyarrow.parquet as pq
        tok = Tokenizer.from_file(os.path.join(PD, "minilm_tokenizer.json"))
        tok.enable_truncation(128); tok.enable_padding(length=None)
        t = pq.read_table(os.path.join(PD, "agnews_train.parquet")).to_pandas()
        rs = np.random.default_rng(0).permutation(len(t))[:20000]
        texts = t.text.to_numpy()[rs].tolist(); y = t.label.to_numpy()[rs].astype(int)
        sess = ort.InferenceSession(os.path.join(PD, "minilm.onnx"), so)
        names = [i.name for i in sess.get_inputs()]; feats = []
        for i in range(0, len(texts), 64):
            enc = tok.encode_batch(texts[i:i + 64])
            ids = np.array([e.ids for e in enc], np.int64); am = np.array([e.attention_mask for e in enc], np.int64)
            feed = {"input_ids": ids, "attention_mask": am}
            if "token_type_ids" in names:
                feed["token_type_ids"] = np.zeros_like(ids)
            h = sess.run(None, feed)[0]
            m = am[..., None].astype(np.float32); f = (h * m).sum(1) / m.sum(1)
            feats.append(f.astype(np.float32))
            if i % 3200 == 0:
                print(f"  agnews {i} {time.time()-t0:.0f}s", flush=True)
        F = np.concatenate(feats); np.savez(fn, X=F, y=y)
    print("done", job, f"{time.time()-t0:.0f}s", flush=True)
