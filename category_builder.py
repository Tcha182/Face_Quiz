"""Pipeline to build a new quiz category from a user-provided topic.

Steps:
1. Ask an LLM for a list of famous people in the category, with genders,
   fame levels and short descriptions.
2. Fetch each person's portrait from Wikipedia (MediaWiki API).
3. Detect the face with OpenCV, crop a square around it and resize it to the
   standard picture format used by the quiz.
"""

import io
import json
import re
import time
import unicodedata
from urllib.parse import urlsplit

import cv2
import numpy as np
import requests
import streamlit as st
from openai import OpenAI
from PIL import Image, ImageOps

WIKI_API_URL = "https://en.wikipedia.org/w/api.php"
WIKIDATA_API_URL = "https://www.wikidata.org/w/api.php"
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
HTTP_HEADERS = {"User-Agent": "FaceQuizBot/1.0 (https://www.corentindetilly.fr/facequiz/; https://github.com/Tcha182/face_quiz)"}
REQUEST_TIMEOUT = 20  # seconds
MAX_REQUEST_ATTEMPTS = 4
MAX_RETRY_WAIT = 10  # seconds

# Portrait format, matching the original dataset: a 500x500 face crop with a
# circular alpha mask and a grey ring border, on a 520x520 transparent canvas.
OUTPUT_IMAGE_SIZE = 500  # px, square face crop before the border is added
FACE_ZOOM_OUT_FACTOR = 2.0  # crop square side relative to the detected face box
CIRCLE_BORDER_SIZE = 10  # px
CIRCLE_BORDER_COLOR = [175, 175, 175, 255]  # RGBA grey ring
MIN_IMAGE_SIDE = 150  # px, reject source images smaller than this

MAX_LLM_ROUNDS = 3  # the LLM is asked again when too many of its picks are duplicates
WIKIDATA_HUMAN = "Q5"

VALID_GENDERS = {"male", "female", "other"}
VALID_FAME_LEVELS = {1, 2, 3}

LLM_SYSTEM_PROMPT = "You are a careful assistant that produces structured data for a face-recognition quiz."

LLM_USER_PROMPT_TEMPLATE = """List {n} real famous people for the quiz category "{category}".

Rules:
- Only real people who have an English Wikipedia page with a portrait photo of their face.
- name: the person's usual name, without any disambiguation suffix in parentheses.
- wikipedia_title: the exact title of their English Wikipedia page, INCLUDING the disambiguation suffix when there is one (e.g. "Chris Evans (actor)").
- fame_level: 1 = world famous, 2 = well known, 3 = known mostly to fans of the field. Aim for a roughly even split across the three levels.
- Include a mix of genders when the category allows it. Use "other" only when neither "male" nor "female" applies.
- short_description: one sentence of at most 20 words describing the person. It is shown as a hint during the quiz, so it MUST NOT contain the person's name (first or last) or initials. Questions from different categories are mixed together in the same quiz, so do NOT assume the category "{category}" is known to the reader (e.g. do not write "this tennis player..." or "in this sport, ..."); the description must stand on its own and state the person's field/profession explicitly.
- Do not include any of these people, they are already in the quiz: {excluded}
"""

LLM_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "people": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "wikipedia_title": {"type": "string"},
                    "gender": {"type": "string", "enum": ["male", "female", "other"]},
                    "fame_level": {"type": "integer", "enum": [1, 2, 3]},
                    "short_description": {"type": "string"},
                },
                "required": ["name", "wikipedia_title", "gender", "fame_level", "short_description"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["people"],
    "additionalProperties": False,
}


def blob_name_for(person_name):
    """GCS path for a person's picture, matching the convention used by the quiz."""
    return "DATA/Pictures/" + person_name.replace(" ", "_") + ".png"


def is_category_allowed(category):
    """Check a user-provided category name with OpenAI's moderation endpoint."""
    client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])
    response = client.moderations.create(model="omni-moderation-latest", input=category)
    return not response.results[0].flagged


def generate_people_with_llm(category, existing_names, n=18):
    """Ask the LLM for a list of people in the category. Returns a list of dicts
    with keys: name, wikipedia_title, gender, fame_level, short_description.

    People already in the quiz are dropped, so the LLM is asked again (up to
    MAX_LLM_ROUNDS times in total) until n new people are found."""
    client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

    seen = {name.strip().lower() for name in existing_names}
    excluded = sorted(set(existing_names))
    people = []
    for _ in range(MAX_LLM_ROUNDS):
        new_people = []
        for entry in _request_people(client, category, excluded, n - len(people)):
            person = _validate_person(entry)
            if person is None or person["name"].lower() in seen:
                continue
            seen.add(person["name"].lower())
            new_people.append(person)
        people.extend(new_people)
        if len(people) >= n or not new_people:
            break
        excluded.extend(person["name"] for person in new_people)
    return people[:n]


def _request_people(client, category, excluded, n):
    """Run a single LLM request and return the raw entries."""
    prompt = LLM_USER_PROMPT_TEMPLATE.format(
        n=n,
        category=category,
        excluded=", ".join(excluded) or "none",
    )
    response = client.chat.completions.create(
        model=st.secrets.get("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[
            {"role": "system", "content": LLM_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "people_list", "strict": True, "schema": LLM_RESPONSE_SCHEMA},
        },
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("the AI model declined to answer")
    return json.loads(content).get("people", [])


def _normalize(text):
    """Lowercase and strip accents, for tolerant name comparisons."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def _strip_suffix(title):
    """Remove a trailing disambiguation suffix: 'Chris Evans (actor)' -> 'Chris Evans'."""
    return re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()


# Name particles that are also ordinary words; never treated as giving away the name
NAME_PARTICLES = {"the", "and", "von", "van", "der", "den", "del", "della", "dos", "das", "bin", "ibn"}


def hide_name_in_hint(name, description):
    """Replace any part of the person's name found in the hint with '___'."""
    name_words = {word for word in re.findall(r"\w+", _normalize(name))
                  if len(word) >= 3 and word not in NAME_PARTICLES}
    masked = re.sub(r"\w+", lambda m: "___" if _normalize(m.group()) in name_words else m.group(), description)
    return re.sub(r"___(?:[\s-]+___)+", "___", masked)


def _validate_person(entry):
    """Sanitize a single LLM-generated entry, returning None if it is unusable."""
    if not isinstance(entry, dict):
        return None
    name = _strip_suffix(str(entry.get("name", "")))
    wikipedia_title = str(entry.get("wikipedia_title", "")).strip() or name
    gender = str(entry.get("gender", "")).strip().lower()
    description = str(entry.get("short_description", "")).strip()
    try:
        fame_level = int(entry.get("fame_level"))
    except (TypeError, ValueError):
        return None
    if not name or not description or gender not in VALID_GENDERS or fame_level not in VALID_FAME_LEVELS:
        return None
    return {
        "name": name,
        "wikipedia_title": wikipedia_title,
        "gender": gender,
        "fame_level": fame_level,
        "short_description": hide_name_in_hint(name, description),
    }


def _http_get(url, **kwargs):
    """requests.get, waiting and retrying when Wikimedia asks to slow down."""
    for attempt in range(MAX_REQUEST_ATTEMPTS):
        response = requests.get(url, **kwargs)
        if response.status_code not in (429, 503) or attempt == MAX_REQUEST_ATTEMPTS - 1:
            return response
        retry_after = response.headers.get("Retry-After", "")
        wait = int(retry_after) if retry_after.isdigit() else 2 ** attempt
        time.sleep(min(wait, MAX_RETRY_WAIT))


def fetch_wikipedia_image(name, wikipedia_title=None):
    """Return the raw bytes of the person's portrait, or None.

    Only pages that Wikidata identifies as a human are accepted. The exact page
    title is tried first, then Wikipedia search results whose title matches the
    name. Falls back to the Wikidata image (P18) if the page has none."""
    image_url = _find_person_image_url(wikipedia_title or name)
    if image_url is None:
        name_words = set(re.findall(r"\w+", _normalize(name)))
        for title in _search_wikipedia_titles(name):
            # Search also returns related pages (relatives, films...): skip them
            if set(re.findall(r"\w+", _normalize(_strip_suffix(title)))) == name_words:
                image_url = _find_person_image_url(title)
                if image_url:
                    break
    if image_url is None or urlsplit(image_url).path.lower().endswith(".svg"):
        return None

    response = _http_get(image_url, headers=HTTP_HEADERS, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.content


def _find_person_image_url(title):
    """Return the portrait URL for a Wikipedia page, or None if it is not about a human."""
    image_url, qid = _query_page(title)
    if qid is None:
        return None
    is_human, wikidata_filename = _query_wikidata_person(qid)
    if not is_human:
        return None
    if image_url is None and wikidata_filename:
        image_url = _query_commons_file_url(wikidata_filename)
    return image_url


def _query_wikidata_person(qid):
    """Return (is_human, image file name or None) for a Wikidata entity."""
    response = _http_get(WIKIDATA_API_URL, params={
        "action": "wbgetentities",
        "ids": qid,
        "props": "claims",
        "format": "json",
    }, headers=HTTP_HEADERS, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    claims = response.json().get("entities", {}).get(qid, {}).get("claims", {})

    def values(prop):
        found = [c.get("mainsnak", {}).get("datavalue", {}).get("value") for c in claims.get(prop, [])]
        return [value for value in found if value]

    is_human = any(value.get("id") == WIKIDATA_HUMAN for value in values("P31"))
    images = values("P18")
    return is_human, images[0] if images else None


def _query_commons_file_url(filename):
    """Resolve a Wikimedia Commons file name to its direct URL, or None."""
    response = _http_get(COMMONS_API_URL, params={
        "action": "query",
        "titles": f"File:{filename}",
        "prop": "imageinfo",
        "iiprop": "url",
        "format": "json",
    }, headers=HTTP_HEADERS, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    for page in response.json().get("query", {}).get("pages", {}).values():
        if page.get("imageinfo"):
            return page["imageinfo"][0]["url"]
    return None


def _query_page(title):
    """Return (main image URL, Wikidata id) of a Wikipedia page, following redirects.

    Either can be None; the id is None for missing and disambiguation pages."""
    params = {
        "action": "query",
        "titles": title,
        "prop": "pageimages|pageprops",
        "piprop": "original",
        "redirects": 1,
        "format": "json",
    }
    response = _http_get(WIKI_API_URL, params=params, headers=HTTP_HEADERS, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    for page in response.json().get("query", {}).get("pages", {}).values():
        props = page.get("pageprops", {})
        if "disambiguation" in props:
            continue
        return page.get("original", {}).get("source"), props.get("wikibase_item")
    return None, None


def _search_wikipedia_titles(name):
    """Return the titles of the best Wikipedia search matches for a name."""
    params = {
        "action": "query",
        "list": "search",
        "srsearch": name,
        "srlimit": 5,
        "format": "json",
    }
    response = _http_get(WIKI_API_URL, params=params, headers=HTTP_HEADERS, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return [result["title"] for result in response.json().get("query", {}).get("search", [])]


@st.cache_resource
def _get_face_cascade():
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def detect_and_crop_face(image_bytes):
    """Build a circular portrait centered on the largest detected face.

    Matches the format of the original dataset: the face box is zoomed out to a
    square, resized to OUTPUT_IMAGE_SIZE, masked to a circle with a grey ring
    border on a transparent canvas. Returns the RGBA PNG bytes, or None if the
    image is unusable (too small, unreadable, or no face found)."""
    try:
        # Apply the EXIF orientation, otherwise some photos come out sideways
        pil_image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    except Exception:
        return None

    width, height = pil_image.size
    if min(width, height) < MIN_IMAGE_SIDE:
        return None

    # Downscale very large images before detection to keep it fast.
    detection_scale = min(1.0, 1200 / max(width, height))
    if detection_scale < 1.0:
        detection_image = pil_image.resize(
            (int(width * detection_scale), int(height * detection_scale)), Image.LANCZOS
        )
    else:
        detection_image = pil_image

    bgr = cv2.cvtColor(np.array(detection_image), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = _get_face_cascade().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

    if len(faces) == 0:
        return None

    # Largest face, mapped back to full-resolution coordinates
    x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
    x, y, w, h = (int(v / detection_scale) for v in (x, y, w, h))

    # Zoom out around the face box to a square, clamped to the image bounds
    center_x = x + w / 2
    center_y = y + h / 2
    half_side = max(w, h) * FACE_ZOOM_OUT_FACTOR / 2
    half_side = min(half_side, width / 2, height / 2)

    left = int(np.clip(center_x - half_side, 0, width - 2 * half_side))
    top = int(np.clip(center_y - half_side, 0, height - 2 * half_side))
    side = int(2 * half_side)

    cropped = pil_image.crop((left, top, left + side, top + side))
    cropped = cropped.resize((OUTPUT_IMAGE_SIZE, OUTPUT_IMAGE_SIZE), Image.LANCZOS)

    portrait = mask_to_circle_with_border(np.array(cropped.convert("RGBA")))

    output = io.BytesIO()
    Image.fromarray(portrait).save(output, format="PNG")
    return output.getvalue()


def mask_to_circle_with_border(image, border_size=CIRCLE_BORDER_SIZE, border_color=None):
    """Apply a circular alpha mask with a ring border to an RGBA image array,
    reproducing the format of the original dataset's portraits."""
    if border_color is None:
        border_color = CIRCLE_BORDER_COLOR

    # Circular mask: pixels outside the circle become fully transparent
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    center = (image.shape[1] // 2, image.shape[0] // 2)
    radius = min(image.shape[:2]) // 2
    cv2.circle(mask, center, radius, 1, -1)

    masked_image = image.copy()
    masked_image[mask == 0] = [0, 0, 0, 0]

    # Transparent border around the image, then the ring drawn on top
    bordered_image = cv2.copyMakeBorder(
        masked_image,
        top=border_size,
        bottom=border_size,
        left=border_size,
        right=border_size,
        borderType=cv2.BORDER_CONSTANT,
        value=[0, 0, 0, 0],
    )
    cv2.circle(
        bordered_image,
        (bordered_image.shape[1] // 2, bordered_image.shape[0] // 2),
        radius,
        border_color,
        border_size,
    )
    return bordered_image


def build_person_picture(name, wikipedia_title=None):
    """Fetch the Wikipedia portrait for a person and return face-cropped PNG bytes.

    Returns (png_bytes, None) on success or (None, reason) on failure."""
    try:
        image_bytes = fetch_wikipedia_image(name, wikipedia_title)
    except requests.RequestException as e:
        return None, f"Wikipedia request failed ({e})"
    if image_bytes is None:
        return None, "no usable Wikipedia picture found"

    png_bytes = detect_and_crop_face(image_bytes)
    if png_bytes is None:
        return None, "no face detected in the Wikipedia picture"
    return png_bytes, None
