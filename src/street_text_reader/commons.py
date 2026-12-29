"""Download freely licensed photos from Wikimedia Commons.

SOURCES.csv records author, licence and page of each photo, as the licences
CC BY and CC BY-SA require.
"""

import csv
import html
import logging
import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "street-text-reader/1.0 (academic project; python-requests)"
WIDTH = 1600
SUFFIXES = {"image/jpeg": ".jpg", "image/png": ".png"}
COLUMNS = ["file", "commons_title", "author", "licence", "licence_url", "source_page"]
# (folder, kind of request, value)
PRESET = [
    ("numbers", "category", "House numbers in France"),
    ("numbers", "search", "house number plate door"),
    ("plaques", "search", "street name plate France"),
    ("plaques", "search", "street name sign Paris"),
    ("plaques", "search", "street sign Morocco"),
    ("signs", "search", "direction sign town France"),
    ("signs", "search", "information sign street"),
    ("storefronts", "search", "shop sign storefront text"),
]


def is_free_licence(name: str) -> bool:
    """Accept CC0, public domain, CC BY and CC BY-SA; reject NC and ND."""
    parts = re.split(r"[\s-]+", name.upper())
    if "NC" in parts or "ND" in parts:
        return False
    return (
        parts[:2] == ["CC", "BY"]
        or parts[0] in {"CC0", "PD"}
        or "PUBLIC DOMAIN" in name.upper()
    )


def plain_text(markup: str) -> str:
    """Remove HTML tags and join all white space, also line breaks."""
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", markup)).split())


def next_number(folder: Path) -> int:
    """Number behind the highest one, so that gaps never overwrite a photo."""
    matches = (re.search(r"_(\d+)$", file.stem) for file in folder.iterdir())
    return max((int(match[1]) for match in matches if match), default=0) + 1


def known_titles(sources: Path) -> set[str]:
    if not sources.is_file():
        return set()
    with sources.open(encoding="utf-8", newline="") as file:
        return {row["commons_title"] for row in csv.DictReader(file)}


def _pages(
    session: requests.Session, kind: str, value: str
) -> Iterator[tuple[str, dict[str, Any]]]:
    params: dict[str, Any] = {
        "action": "query",
        "format": "json",
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|mime",
        "iiurlwidth": WIDTH,
    }
    if kind == "category":
        params |= {"generator": "categorymembers", "gcmtitle": f"Category:{value}"}
        params |= {"gcmtype": "file", "gcmlimit": 50}
    else:
        params |= {"generator": "search", "gsrsearch": f"filetype:bitmap {value}"}
        params |= {"gsrnamespace": 6, "gsrlimit": 50}
    while True:
        response = session.get(API, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        for page in data.get("query", {}).get("pages", {}).values():
            if page.get("imageinfo"):
                yield page["title"], page["imageinfo"][0]
        if "continue" not in data:
            return
        params |= data["continue"]
        time.sleep(0.5)  # be polite to the service


def download(images: Path, folder: str, kind: str, value: str, count: int) -> int:
    """Download up to `count` new photos into a folder; return how many."""
    target, sources = images / folder, images.parent / "SOURCES.csv"
    target.mkdir(parents=True, exist_ok=True)
    seen = known_titles(sources)
    is_new = not sources.exists()
    saved = 0
    with (
        requests.Session() as session,
        sources.open("a", newline="", encoding="utf-8") as file,
    ):
        session.headers["User-Agent"] = USER_AGENT
        table = csv.writer(file)
        if is_new:
            table.writerow(COLUMNS)
        for title, info in _pages(session, kind, value):
            if saved == count:
                break
            meta = {k: v.get("value", "") for k, v in info["extmetadata"].items()}
            licence = str(meta.get("LicenseShortName", ""))
            suffix = SUFFIXES.get(info.get("mime", ""))
            if title in seen or suffix is None or not is_free_licence(licence):
                continue
            try:
                url = info.get("thumburl") or info["url"]
                photo = session.get(url, timeout=60)
                photo.raise_for_status()
            except requests.RequestException as error:
                logger.warning("failed for %s: %s", title, error)
                continue
            name = f"{folder}_{next_number(target):03d}{suffix}"
            (target / name).write_bytes(photo.content)
            author = plain_text(str(meta.get("Artist", "")))
            row = [f"{folder}/{name}", title, author, licence]
            table.writerow([*row, meta.get("LicenseUrl", ""), info["descriptionurl"]])
            file.flush()
            seen.add(title)
            saved += 1
            logger.info("%s (%s)", name, licence)
            time.sleep(0.3)
    return saved
