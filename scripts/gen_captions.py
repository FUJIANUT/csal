"""Generate dense captions for every Twitter-15/17 image.

Supported captioners: BLIP, BLIP-2, Qwen2.5-VL (auto-detected from --model).

Output: data/captions/twitter{15,17}[suffix].jsonl with one JSON per line:
    {"img_id": "1015799", "caption": "..."}

Resumes automatically if the output file already has entries.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(__file__).resolve().parents[2] / "data"


def list_images(ds: str) -> list[tuple[str, Path]]:
    img_dir = DATA_ROOT / "images" / ds
    items = []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".gif", ".bmp"):
            items.append((p.stem, p))
    return items


def load_done(out_path: Path) -> set[str]:
    if not out_path.exists():
        return set()
    done = set()
    with open(out_path) as f:
        for line in f:
            try:
                done.add(json.loads(line)["img_id"])
            except Exception:
                pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["twitter2015", "twitter2017", "both"],
                    default="both")
    ap.add_argument("--model", default="Salesforce/blip-image-captioning-large")
    ap.add_argument("--prompt", default="a photo of")
    ap.add_argument("--max_new_tokens", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--out_dir", default=str(DATA_ROOT / "captions"))
    ap.add_argument("--caption_suffix", default="",
                    help="suffix appended to output filename, e.g. '_qwen25vl'")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"device {device}")

    # Detect model family
    model_lower = args.model.lower()
    is_qwen = "qwen" in model_lower
    is_blip2 = (not is_qwen) and ("blip2" in model_lower)
    model_tag = "qwen" if is_qwen else ("blip2" if is_blip2 else "blip")
    print(f"loading {args.model} (fp16, type={model_tag}) ...")
    t0 = time.time()

    if is_qwen:
        from transformers import AutoProcessor
        # Qwen2.5-VL has its own class; Qwen2-VL uses the older Qwen2VLForConditionalGeneration
        if "2.5" in args.model or "2_5" in args.model:
            from transformers import Qwen2_5_VLForConditionalGeneration
            model_cls = Qwen2_5_VLForConditionalGeneration
        else:
            from transformers import Qwen2VLForConditionalGeneration
            model_cls = Qwen2VLForConditionalGeneration
        processor = AutoProcessor.from_pretrained(args.model)
        model = model_cls.from_pretrained(
            args.model, torch_dtype=torch.float16,
        ).to(device)
    elif is_blip2:
        from transformers import Blip2ForConditionalGeneration, Blip2Processor
        processor = Blip2Processor.from_pretrained(args.model, use_fast=False)
        model = Blip2ForConditionalGeneration.from_pretrained(
            args.model, torch_dtype=torch.float16,
        ).to(device)
    else:
        from transformers import BlipForConditionalGeneration, BlipProcessor
        processor = BlipProcessor.from_pretrained(args.model)
        model = BlipForConditionalGeneration.from_pretrained(
            args.model, torch_dtype=torch.float16,
        ).to(device)
    model.eval()
    print(f"  loaded in {time.time()-t0:.1f}s")

    datasets = ["twitter2015", "twitter2017"] if args.dataset == "both" else [args.dataset]
    for ds in datasets:
        out_path = out_dir / f"{ds}{args.caption_suffix}.jsonl"
        items = list_images(ds)
        done = load_done(out_path)
        todo = [it for it in items if it[0] not in done]
        print(f"\n{ds}: total={len(items)}  done={len(done)}  todo={len(todo)}")
        if not todo:
            continue

        with open(out_path, "a") as f:
            if is_qwen:
                # Qwen2.5-VL: use chat template, process per-batch
                for i in tqdm(range(0, len(todo), args.batch_size),
                              desc=f"caption {ds}"):
                    batch = todo[i:i + args.batch_size]
                    imgs, ids = [], []
                    for img_id, p in batch:
                        try:
                            im = Image.open(p).convert("RGB")
                            imgs.append(im)
                            ids.append(img_id)
                        except Exception as e:
                            print(f"  skip {p.name}: {e}")
                    if not imgs:
                        continue
                    # Build chat-template texts for each image
                    texts = []
                    for im in imgs:
                        messages = [{"role": "user", "content": [
                            {"type": "image", "image": im},
                            {"type": "text", "text": args.prompt},
                        ]}]
                        texts.append(processor.apply_chat_template(
                            messages, tokenize=False, add_generation_prompt=True))
                    inputs = processor(text=texts, images=imgs,
                                       return_tensors="pt", padding=True)
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    with torch.no_grad():
                        out_ids = model.generate(
                            **inputs,
                            max_new_tokens=args.max_new_tokens,
                        )
                    decoded = processor.batch_decode(
                        out_ids, skip_special_tokens=True)
                    for img_id, t in zip(ids, decoded):
                        cap = t.strip()
                        f.write(json.dumps({"img_id": img_id,
                                            "caption": cap}) + "\n")
                    f.flush()
            else:
                # BLIP / BLIP-2 path (unchanged logic)
                for i in tqdm(range(0, len(todo), args.batch_size),
                              desc=f"caption {ds}"):
                    batch = todo[i:i + args.batch_size]
                    imgs, ids = [], []
                    for img_id, p in batch:
                        try:
                            im = Image.open(p).convert("RGB")
                            imgs.append(im)
                            ids.append(img_id)
                        except Exception as e:
                            print(f"  skip {p.name}: {e}")
                    if not imgs:
                        continue
                    prompts = [args.prompt] * len(imgs)
                    enc = processor(images=imgs, text=prompts,
                                    return_tensors="pt", padding=True)
                    inputs = {k: v.to(device) for k, v in enc.items()}
                    inputs["pixel_values"] = inputs["pixel_values"].to(
                        torch.float16)
                    with torch.no_grad():
                        out_ids = model.generate(
                            **inputs,
                            max_new_tokens=args.max_new_tokens,
                            num_beams=3, do_sample=False)
                    texts = processor.batch_decode(out_ids,
                                                   skip_special_tokens=True)
                    for img_id, t in zip(ids, texts):
                        cap = t.strip()
                        f.write(json.dumps({"img_id": img_id,
                                            "caption": cap}) + "\n")
                    f.flush()
        print(f"  wrote {out_path}")


if __name__ == "__main__":
    main()
