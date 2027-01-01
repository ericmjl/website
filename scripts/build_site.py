"""Build the site and preserve old URLs with static redirect pages and asset copies."""

import html
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"


def generate():
    redirects = json.loads(
        (ROOT / "configs/redirects.json").read_text(encoding="utf-8")
    )
    for item in redirects:
        source = SITE / item["from"].strip("/")
        target = SITE / item["to"].strip("/")
        if not (target / "index.html").is_file():
            raise SystemExit(f"Redirect target does not exist: {item['to']}")
        source.mkdir(parents=True, exist_ok=True)
        to = item["to"]
        canonical = "https://ericmjl.github.io" + to
        escaped = html.escape(to, quote=True)
        page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>This post has moved</title>
<link rel="canonical" href="{html.escape(canonical, quote=True)}">
<script>
(function () {{
  var target = {json.dumps(to)};
  window.location.replace(target + window.location.search + window.location.hash);
}})();
</script>
<meta http-equiv="refresh" content="0; url={escaped}">
</head>
<body>
<p>This post has moved to <a href="{escaped}">{escaped}</a>.</p>
</body>
</html>
"""
        (source / "index.html").write_text(page, encoding="utf-8")
        for name in item.get("assets", []):
            asset = target / name
            if not asset.is_file():
                raise SystemExit(f"Redirect asset does not exist: {item['to']}{name}")
            shutil.copyfile(asset, source / name)


if __name__ == "__main__":
    subprocess.run(["lektor", "build", "--output-path", "site/"], cwd=ROOT, check=True)
    generate()
