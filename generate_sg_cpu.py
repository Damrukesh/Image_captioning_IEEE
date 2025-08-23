import os
import json
import math
import argparse
from typing import List, Dict, Any, Tuple
import tensorflow as tf


import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torchvision
from torchvision.transforms import functional as F
from sentence_transformers import SentenceTransformer
from pickle import dump


def load_image_paths(images_dir: str, split_file: str, max_images: int = None) -> List[str]:
    with open(split_file, "r") as f:
        names = [ln.strip() for ln in f if ln.strip()]
    full = [os.path.join(images_dir, nm) for nm in names if os.path.exists(os.path.join(images_dir, nm))]
    if max_images is not None:
        full = full[:max_images]
    return full


def iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0.0, (xa2 - xa1)) * max(0.0, (ya2 - ya1))
    area_b = max(0.0, (xb2 - xb1)) * max(0.0, (yb2 - yb1))
    denom = area_a + area_b - inter + 1e-6
    return float(inter / denom)


def center(box: np.ndarray) -> Tuple[float, float]:
    x1, y1, x2, y2 = box
    return float((x1 + x2) / 2.0), float((y1 + y2) / 2.0)


def relation_candidates(subj_box: np.ndarray, obj_box: np.ndarray, img_h: int, img_w: int) -> List[Tuple[str, float]]:
    # Simple geometric relations with heuristic scores
    sx, sy = center(subj_box)
    ox, oy = center(obj_box)
    dx = (ox - sx) / max(1.0, img_w)
    dy = (oy - sy) / max(1.0, img_h)
    d = math.sqrt(dx * dx + dy * dy)
    rels: List[Tuple[str, float]] = []

    # left/right/above/below
    if sx + 0.02 < ox:
        rels.append(("left of", min(1.0, abs(dx) * 4.0)))
    if sx - 0.02 > ox:
        rels.append(("right of", min(1.0, abs(dx) * 4.0)))
    if sy + 0.02 < oy:
        rels.append(("above", min(1.0, abs(dy) * 4.0)))
    if sy - 0.02 > oy:
        rels.append(("below", min(1.0, abs(dy) * 4.0)))

    # overlap / near / inside / around
    ov = iou(subj_box, obj_box)
    if ov > 0.5:
        rels.append(("overlapping", float(ov)))
    if d < 0.15:
        rels.append(("near", float(0.8 - d)))

    # on/under via vertical adjacency and horizontal overlap
    x1a, y1a, x2a, y2a = subj_box
    x1b, y1b, x2b, y2b = obj_box
    horiz_overlap = max(0.0, min(x2a, x2b) - max(x1a, x1b)) / (max(1.0, min(x2a - x1a, x2b - x1b)))
    if y2a <= y1b + 0.03 * img_h and horiz_overlap > 0.5:
        rels.append(("on", min(1.0, 0.5 + horiz_overlap)))
    if y2b <= y1a + 0.03 * img_h and horiz_overlap > 0.5:
        rels.append(("under", min(1.0, 0.5 + horiz_overlap)))

    # inside if subj inside obj
    if x1a >= x1b and y1a >= y1b and x2a <= x2b and y2a <= y2b:
        rels.append(("inside", 0.9))

    # cap to top 2 per pair
    rels.sort(key=lambda t: t[1], reverse=True)
    return rels[:2]


def build_detector() -> torchvision.models.detection.FasterRCNN:
    # Use CPU-friendly pre-trained detector (COCO classes)
    try:
        weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=weights)
        cats = weights.meta.get("categories", None)
    except Exception:
        # fallback to v1 if v2 unavailable
        weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)
        cats = weights.meta.get("categories", None)
    model.eval()
    return model


def detect_objects(model, image: Image.Image, score_thresh: float, max_objects: int) -> List[Dict[str, Any]]:
    img_tensor = F.to_tensor(image)
    with torch.no_grad():
        out = model([img_tensor])[0]
    scores = out["scores"].cpu().numpy()
    boxes = out["boxes"].cpu().numpy()
    labels = out["labels"].cpu().numpy()
    keep = scores >= score_thresh
    boxes, labels, scores = boxes[keep], labels[keep], scores[keep]
    # sort by score
    order = np.argsort(-scores)
    boxes = boxes[order][:max_objects]
    labels = labels[order][:max_objects]
    scores = scores[order][:max_objects]
    return [
        {"box": boxes[i].astype(float), "label": int(labels[i]), "score": float(scores[i])}
        for i in range(boxes.shape[0])
    ]


def label_names(indices: List[int], categories: List[str]) -> List[str]:
    names = []
    for idx in indices:
        if categories and 0 <= idx - 1 < len(categories):
            names.append(categories[idx - 1])  # COCO classes are 1-indexed in torchvision outputs
        else:
            names.append(f"class_{idx}")
    return names


def build_embeddings(triples: List[Tuple[str, str, str, float]], st_model: SentenceTransformer) -> np.ndarray:
    if not triples:
        return np.zeros((768,), dtype=np.float32)
    phrases = [f"{s} {p} {o}" for s, p, o, _ in triples]
    weights = np.array([max(0.0, float(w)) for _, _, _, w in triples], dtype=np.float32)
    if weights.sum() <= 1e-6:
        weights = np.ones_like(weights)
    weights = weights / weights.sum()
    embs = st_model.encode(phrases, convert_to_numpy=True, normalize_embeddings=True)
    vec = (embs * weights[:, None]).sum(axis=0)
    return vec.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images_dir", default="Flickr8k_Dataset/Flicker8k_Dataset")
    parser.add_argument("--train_split", default="Flickr8k_text/Flickr_8k.trainImages.txt")
    parser.add_argument("--out_raw", default="sg_raw.jsonl")
    parser.add_argument("--out_features", default="sg_features.p")
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--max_objects", type=int, default=10)
    parser.add_argument("--score_thresh", type=float, default=0.6)
    args = parser.parse_args()

    device = torch.device("cpu")
    torch.set_grad_enabled(False)

    print("Loading detector (CPU)...")
    model = build_detector().to(device)

    # Categories meta
    try:
        weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        categories = weights.meta.get("categories", None)
    except Exception:
        weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        categories = weights.meta.get("categories", None)

    print("Loading sentence-transformer...")
    st = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

    images = load_image_paths(args.images_dir, args.train_split, args.max_images)
    print(f"Images to process: {len(images)}")

    sg_feats: Dict[str, np.ndarray] = {}
    with open(args.out_raw, "w", encoding="utf-8") as fout:
        for img_path in tqdm(images):
            try:
                image = Image.open(img_path).convert("RGB")
            except Exception:
                continue
            W, H = image.size

            dets = detect_objects(model, image, args.score_thresh, args.max_objects)
            if not dets:
                filename = os.path.basename(img_path)
                sg_feats[filename] = np.zeros((1, 768), dtype=np.float32)
                rec = {"image": filename, "objects": [], "relations": []}
                fout.write(json.dumps(rec) + "\n")
                continue

            idxs = [d["label"] for d in dets]
            names = label_names(idxs, categories)

            objects = []
            for d, name in zip(dets, names):
                x1, y1, x2, y2 = [float(v) for v in d["box"]]
                objects.append({
                    "label": name,
                    "score": float(d["score"]),
                    "box": [x1, y1, x2, y2]
                })

            # Pairwise relations
            relations = []
            triples_for_embed: List[Tuple[str, str, str, float]] = []
            for i in range(len(objects)):
                for j in range(len(objects)):
                    if i == j:
                        continue
                    s = objects[i]
                    o = objects[j]
                    rels = relation_candidates(np.array(s["box"]), np.array(o["box"]), H, W)
                    for pred, score in rels:
                        relations.append({
                            "subject": s["label"],
                            "object": o["label"],
                            "predicate": pred,
                            "score": float(score)
                        })
                        triples_for_embed.append((s["label"], pred, o["label"], float(score)))

            filename = os.path.basename(img_path)
            rec = {"image": filename, "objects": objects, "relations": relations}
            fout.write(json.dumps(rec) + "\n")

            vec = build_embeddings(triples_for_embed, st)
            sg_feats[filename] = vec[None, :]

    dump(sg_feats, open(args.out_features, "wb"))
    print(f"Wrote {len(sg_feats)} features to {args.out_features}")
    print(f"Raw scene graphs written to {args.out_raw}")


if __name__ == "__main__":
    main()

