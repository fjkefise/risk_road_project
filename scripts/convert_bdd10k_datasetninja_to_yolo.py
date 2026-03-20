import json
from pathlib import Path

# --- paths ---
SRC = Path("/home/semyon/Загрузки/road_risk_project/bdd100k_-images-10k-DatasetNinja")
OUT = Path("/home/semyon/Загрузки/road_risk_project/datasets/bdd10k_yolo")

# --- choose classes (order matters) ---
CLASSES = ["car", "bus", "truck", "van", "motorcycle", "bicycle", "person"]
cls2id = {c: i for i, c in enumerate(CLASSES)}

SPLITS = ["train", "val"]  # ignore test

def bbox_from_polygon(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)

def bbox_from_rect(points):
    (x1, y1), (x2, y2) = points
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)

def clip(v, lo, hi):
    return max(lo, min(hi, v))

def to_yolo_line(cls_id, x1, y1, x2, y2, w, h):
    # clip
    x1 = clip(x1, 0, w - 1)
    x2 = clip(x2, 0, w - 1)
    y1 = clip(y1, 0, h - 1)
    y2 = clip(y2, 0, h - 1)

    bw = x2 - x1
    bh = y2 - y1
    if bw <= 1 or bh <= 1:
        return None

    xc = x1 + bw / 2
    yc = y1 + bh / 2

    return f"{cls_id} {xc / w:.6f} {yc / h:.6f} {bw / w:.6f} {bh / h:.6f}"

def convert_one(json_path: Path, label_out: Path):
    data = json.loads(json_path.read_text(encoding="utf-8"))
    w = data["size"]["width"]
    h = data["size"]["height"]

    objects = data.get("objects", [])

    # Strategy: prefer rectangles; use polygons only if no rectangle exists for that class+nearby box
    rects = []
    polys = []

    for obj in objects:
        cls = obj.get("classTitle")
        if cls not in cls2id:
            continue
        gtype = obj.get("geometryType")
        exterior = obj.get("points", {}).get("exterior", [])
        if not exterior:
            continue

        if gtype == "rectangle":
            x1, y1, x2, y2 = bbox_from_rect(exterior)
            rects.append((cls, x1, y1, x2, y2))
        elif gtype == "polygon":
            x1, y1, x2, y2 = bbox_from_polygon(exterior)
            polys.append((cls, x1, y1, x2, y2))

    # If rects exist -> use only them; else use polygons
    chosen = rects if rects else polys

    lines = []
    for cls, x1, y1, x2, y2 in chosen:
        line = to_yolo_line(cls2id[cls], x1, y1, x2, y2, w, h)
        if line:
            lines.append(line)

    label_out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

def main():
    # create folders
    for split in SPLITS:
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    total = 0
    for split in SPLITS:
        img_dir = SRC / split / "img"
        ann_dir = SRC / split / "ann"

        imgs = sorted(img_dir.glob("*.jpg"))
        print(f"{split}: found {len(imgs)} images")

        for img_path in imgs:
            stem = img_path.name  # includes .jpg
            json_path = ann_dir / f"{stem}.json"
            if not json_path.exists():
                # if missing annotation, create empty label (still OK)
                (OUT / "labels" / split / f"{img_path.stem}.txt").write_text("", encoding="utf-8")
            else:
                convert_one(json_path, OUT / "labels" / split / f"{img_path.stem}.txt")

            # copy/symlink images (symlink is faster)
            out_img = OUT / "images" / split / img_path.name
            if not out_img.exists():
                out_img.symlink_to(img_path)

            total += 1
            if total % 500 == 0:
                print(f"processed {total}...")

    # write data.yaml
    yaml = f"""path: {OUT}
train: images/train
val: images/val

names:
"""
    for i, c in enumerate(CLASSES):
        yaml += f"  {i}: {c}\n"

    (OUT / "data.yaml").write_text(yaml, encoding="utf-8")
    print("DONE.")
    print("data.yaml:", OUT / "data.yaml")

if __name__ == "__main__":
    main()
