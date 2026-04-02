from pathlib import Path
import random

from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = REPO_ROOT / "dummy_images"
IMAGE_SIZE = 224
IMAGES_PER_CLASS = 20
RANDOM_SEED = 7


def random_color(min_value: int = 20, max_value: int = 220) -> tuple[int, int, int]:
    return tuple(random.randint(min_value, max_value) for _ in range(3))


def create_shape_image(shape: str, image_size: int = IMAGE_SIZE) -> Image.Image:
    background_color = random_color(210, 255)
    foreground_color = random_color(20, 180)
    image = Image.new("RGB", (image_size, image_size), background_color)
    draw = ImageDraw.Draw(image)

    margin = 40
    jitter = 18
    left = margin + random.randint(-jitter, jitter)
    top = margin + random.randint(-jitter, jitter)
    right = image_size - margin + random.randint(-jitter, jitter)
    bottom = image_size - margin + random.randint(-jitter, jitter)
    bbox = [left, top, right, bottom]

    if shape == "square":
        draw.rectangle(bbox, fill=foreground_color)
    elif shape == "circle":
        draw.ellipse(bbox, fill=foreground_color)
    else:
        raise ValueError(f"Unsupported shape: {shape}")

    return image


def clear_existing_pngs(folder: Path) -> None:
    if not folder.exists():
        return
    for image_path in folder.glob("*.png"):
        image_path.unlink()


def main() -> None:
    random.seed(RANDOM_SEED)

    for class_name in ("square", "circle"):
        class_dir = OUTPUT_ROOT / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        clear_existing_pngs(class_dir)

        for index in range(IMAGES_PER_CLASS):
            image = create_shape_image(class_name)
            image.save(class_dir / f"{class_name}_{index:02d}.png")

    print(f"Created dataset in: {OUTPUT_ROOT}")
    for class_name in ("square", "circle"):
        class_dir = OUTPUT_ROOT / class_name
        count = len(list(class_dir.glob("*.png")))
        print(f"{class_name}: {count} images")


if __name__ == "__main__":
    main()
