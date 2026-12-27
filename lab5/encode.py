"""Extract frozen social-text and two-view image representations."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .data import DEFAULT_ROOT, LABELS, Post, load_posts


MODELS = {
    "twitter": (
        "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7",
        "4d24a3e32a88ed1c4e5b789fc6644e2e767500554e954b27dccf52a8e762cbae",
    ),
    "clip": (
        "openai/clip-vit-base-patch32",
        "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
    ),
}
DIMS = {"roberta": 768, "sentiment": 3, "center": 512, "full": 512}
FEATURES = Path("work/features.npz")
MODEL_DIR = Path("work/models")
REQUIRED = {
    "twitter": ("config.json", "merges.txt", "vocab.json", "special_tokens_map.json"),
    "clip": ("config.json", "preprocessor_config.json"),
}


def model_path(key: str, directory: Path = MODEL_DIR, offline: bool = False) -> Path:
    name, revision, checksum = MODELS[key]
    path = directory / key
    weights = path / "pytorch_model.bin"
    required = (*REQUIRED[key], weights.name)
    missing = [filename for filename in required if not (path / filename).is_file()]
    if missing and not offline:
        from huggingface_hub import snapshot_download

        snapshot_download(name, revision=revision, local_dir=path, allow_patterns=missing)
        missing = [filename for filename in required if not (path / filename).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing in {path}: {', '.join(missing)}. On a connected machine run "
            "python -m lab5.encode --prepare-only and copy both model directories."
        )
    with weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != checksum:
            raise ValueError(f"Unexpected checkpoint in {path}. Check the pinned revision.")
    return path


def batches(posts, size):
    for begin in range(0, len(posts), size):
        batch = posts[begin:begin + size]
        yield batch
        if begin % (20 * size) == 0 or begin + size >= len(posts):
            print(f"  {begin + len(batch)}/{len(posts)}", flush=True)


def encode_text(posts, device, size, path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True
    ).eval().to(device)
    if tuple(model.config.id2label[i] for i in range(3)) != LABELS:
        raise ValueError("Sentiment head uses a different label order")
    features, probabilities = [], []
    for batch in batches(posts, size):
        tokens = tokenizer([p.text for p in batch], max_length=128, truncation=True,
                           padding=True, return_tensors="pt").to(device)
        result = model(**tokens, output_hidden_states=True)
        # Mean pooling retains word information beyond the sentiment head.
        mask = tokens.attention_mask.unsqueeze(-1)
        hidden = (result.hidden_states[-2] * mask).sum(1) / mask.sum(1)
        features.append(hidden.cpu().numpy())
        probabilities.append(result.logits.softmax(-1).cpu().numpy())
    return {"roberta": np.vstack(features), "sentiment": np.vstack(probabilities)}


def views(path: Path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    # CLIP's default center crop can discard captions near the edges.
    full = ImageOps.pad(image, (224, 224), method=Image.Resampling.BICUBIC,
                        color=(123, 117, 104))
    return image, full


def encode_images(posts, device, size, path):
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    processor = CLIPImageProcessor.from_pretrained(path, local_files_only=True)
    model = CLIPVisionModelWithProjection.from_pretrained(
        path, local_files_only=True
    ).eval().to(device)
    center, full = [], []
    for batch in batches(posts, size):
        originals, padded = zip(*(views(p.image) for p in batch))
        pixels = processor(images=[*originals, *padded], return_tensors="pt").pixel_values
        vectors = model(pixel_values=pixels.to(device)).image_embeds.cpu().numpy()
        center.append(vectors[:len(batch)])
        full.append(vectors[len(batch):])
    return {"center": np.vstack(center), "full": np.vstack(full)}


def fingerprint(posts: list[Post]) -> str:
    digest = hashlib.sha256(str(MODELS).encode())
    for p in posts:
        digest.update(f"{p.guid}\0{p.digest}\0{p.text}\n".encode())
    return digest.hexdigest()


def load_features(posts: list[Post], path: Path = FEATURES) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        if archive["fingerprint"].item() != fingerprint(posts):
            raise ValueError("Inputs or encoder versions changed. Run python -m lab5.encode")
        result = {key: archive[key] for key in DIMS}
    for key, x in result.items():
        if x.shape != (len(posts), DIMS[key]) or not np.isfinite(x).all():
            raise ValueError(f"Malformed {key} features")
    return result


def main():
    os.environ.setdefault("USE_TF", "0")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=FEATURES)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", help="Defaults to cuda when available, otherwise cpu")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--offline", action="store_true", help="Never fetch missing assets")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Fetch or verify the two checkpoints without reading course data")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    if not args.prepare_only:
        train, test = load_posts(args.data)
    paths = {}
    for key in MODELS:
        paths[key] = model_path(key, args.model_dir, args.offline)
        print(f"Verified {key} weights in {paths[key]}", flush=True)
    if args.prepare_only:
        return
    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    posts = train + test
    print(f"{len(posts)} posts on {device}", flush=True)
    with torch.inference_mode():
        print("CLIP", flush=True)
        features = encode_images(posts, device, args.batch_size, paths["clip"])
        print("Twitter-RoBERTa", flush=True)
        features.update(encode_text(posts, device, args.batch_size, paths["twitter"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as target:
        np.savez(target, fingerprint=fingerprint(posts), **features)
    print({k: v.shape for k, v in load_features(posts, args.output).items()})


if __name__ == "__main__":
    main()
