"""Generate blog banner images from a self-hosted stable-diffusion.cpp server.

Banners come from ``sd-server`` (stable-diffusion.cpp) on the GB10, reached over
Tailscale through its OpenAI-shaped ``POST /v1/images/generations`` endpoint.
FLUX.2-klein-4B is the default model; Z-Image-Turbo runs on a second port.

Configuration (environment variables):

``BLOGBOT_IMAGE_BASE_URL``
    Base URL of the image server, including ``/v1``. Defaults to FLUX.2-klein
    at ``http://gb10.golden-crocodile.ts.net:8111/v1``. For Z-Image-Turbo use
    ``http://gb10.golden-crocodile.ts.net:8110/v1``.
``BLOGBOT_IMAGE_SIZE``
    ``WIDTHxHEIGHT`` to request. Defaults to ``1536x1024``.
``BLOGBOT_IMAGE_STEPS``
    Optional sampling-step override. Unset uses the server's own default
    (4 for FLUX.2-klein, 8 for Z-Image-Turbo).
``BLOGBOT_IMAGE_API_KEY``
    Optional bearer token, if the server was started with ``--api-key``.
``BLOGBOT_IMAGE_TIMEOUT``
    Request timeout in seconds. Defaults to 600; the first request after the
    server's idle timeout also pays the model load time.
"""

import base64
import json
import os

import requests

DEFAULT_IMAGE_BASE_URL = "http://gb10.golden-crocodile.ts.net:8111/v1"
DEFAULT_IMAGE_SIZE = "1536x1024"

TEXT_FREE_SUFFIX = (
    " Absolutely no text of any kind anywhere in the image: no letters, no "
    "numerals, no digits, no numbers, no words, no labels, no captions, no "
    "signage, no typography, no logos, no watermarks. Every surface that "
    "normally carries writing, such as calendars, clocks, books, paper, "
    "screens, signs, and app icons, is shown blank, blurred, or reduced to "
    "plain color shapes with no marks on it."
)


def generate_banner_image_bytes(prompt: str) -> bytes:
    """Generate a banner image and return raw image bytes.

    :param prompt: Image prompt text. The text-free suffix is appended here, so
        callers do not need to add it.
    :return: Raw PNG bytes.
    :raises RuntimeError: If the response contains no image data.
    :raises requests.HTTPError: If the image server returns an error status.
    """
    base_url = os.environ.get("BLOGBOT_IMAGE_BASE_URL", DEFAULT_IMAGE_BASE_URL)
    size = os.environ.get("BLOGBOT_IMAGE_SIZE", DEFAULT_IMAGE_SIZE)
    steps = os.environ.get("BLOGBOT_IMAGE_STEPS")
    api_key = os.environ.get("BLOGBOT_IMAGE_API_KEY")
    timeout = float(os.environ.get("BLOGBOT_IMAGE_TIMEOUT", "600"))

    full_prompt = prompt.rstrip() + TEXT_FREE_SUFFIX
    if steps:
        # sd-server reads native controls embedded in the prompt.
        extra = json.dumps({"sample_params": {"sample_steps": int(steps)}})
        full_prompt += f" <sd_cpp_extra_args>{extra}</sd_cpp_extra_args>"

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    response = requests.post(
        f"{base_url.rstrip('/')}/images/generations",
        json={"prompt": full_prompt, "size": size, "n": 1, "output_format": "png"},
        headers=headers,
        timeout=timeout,
    )
    response.raise_for_status()
    data = response.json().get("data") or []
    if not data or not data[0].get("b64_json"):
        raise RuntimeError(
            f"No image data in image server response: {response.text[:200]}"
        )
    return base64.b64decode(data[0]["b64_json"])
