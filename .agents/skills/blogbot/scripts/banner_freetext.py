# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "llamabot",
#   "litellm",
#   "pydantic",
#   "rich",
#   "pillow",
#   "requests",
#   "python-dotenv",
# ]
# ///
"""Generate a banner for the Substack jobs post from raw text (no slug).

Adapts blogbot's banner.py to take free text instead of a contents.lr slug,
and writes the image to ~/Downloads.
"""

import sys
from io import BytesIO
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from _glm import generate_structured  # noqa: E402
from banner import BannerImagePrompt, banner_sysprompt  # noqa: E402

load_dotenv(Path.home() / "github/website/.env")

import sys  # noqa: E402

sys.path.insert(0, str(Path.home() / "github/website"))

from apis.blogbot.images import generate_banner_image_bytes  # noqa: E402


def save_image_as_webp(image_bytes: bytes, output_path: Path) -> None:
    img = Image.open(BytesIO(image_bytes))
    if img.mode in ("RGBA", "LA", "P"):
        rgb = Image.new("RGB", img.size, (255, 255, 255))
        if img.mode == "P":
            img = img.convert("RGBA")
        rgb.paste(img, mask=img.split()[-1] if img.mode in ("RGBA", "LA") else None)
        img = rgb
    elif img.mode != "RGB":
        img = img.convert("RGB")
    img.save(output_path, "WEBP", quality=95)


def main():
    text = Path(sys.argv[1]).read_text()
    prompt = generate_structured(
        text, BannerImagePrompt, banner_sysprompt().content
    ).content
    print("PROMPT:", prompt[:300])
    image_bytes = generate_banner_image_bytes(prompt)
    out = Path.home() / "Downloads" / "substack-jobs-banner.webp"
    save_image_as_webp(image_bytes, out)
    print("SAVED:", out)


if __name__ == "__main__":
    main()
