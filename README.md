# Face Quiz

**Play it here: [corentindetilly.fr/facequiz](https://www.corentindetilly.fr/facequiz/)**

A game where you gain points by recognizing famous people, as fast as you can. It started as a learning project to explore various tools and technologies in Python.

## About this repository

The game has had two versions:

- **The original, in this repository**: a Python app built with Streamlit. It is no longer the version online.
- **The current one, on [my site](https://www.corentindetilly.fr/facequiz/)**: a rewrite that runs in the browser, with a small FastAPI service for the data and the custom quizzes. Its code is not in this repository; the page explains how it works.

The rest of this document describes the original.

## Features

- Probabilistic question-picking engine, minimizing recurring questions on consecutive runs while ensuring consistent distribution of categories and difficulty levels.
- Dynamic and interactive quiz interface.
- Scoring based on accuracy and response time.
- Streaks and multipliers to enhance gameplay.
- Review of correct and incorrect answers at the end of the quiz.
- **Create your own category**: type any topic (e.g. *tennis players*) and the app builds a brand-new quiz category on the fly — an LLM generates the list of people with descriptions, their portraits are fetched from Wikipedia (with a Wikidata fallback), and OpenCV detects the faces and produces circular portraits in the standard format before everything is saved to Google Cloud Storage.
- **Category management**: a password-protected Manage tab shows every category with its provenance (original vs. user-created) and creation date, and lets the admin delete categories, cleaning up user-added pictures from storage.

## How it works

- **Streamlit**: the whole interface.
- **LLM**: an OpenAI model (gpt-4o-mini by default) lists the people of a new category and writes their descriptions.
- **Wikipedia**: portraits are fetched through the MediaWiki API, with Wikidata as a fallback.
- **OpenCV**: every portrait is centered on the detected face, cropped to a 500×500 square, masked to a circle with a grey ring border, and saved as a 520×520 RGBA PNG.
- **Google Cloud Storage**: holds the people list (CSV) and the processed pictures.

| File | Role |
| --- | --- |
| `App.py` | The interface, the choice of questions, the scoring and the category management |
| `category_builder.py` | Builds a new category: list of people, portraits, face detection |
| `gcs_utils.py` | Reads and writes the storage bucket |

## Run it locally

```bash
pip install -r requirements.txt
streamlit run App.py
```

The app reads its people list (`DATA/People_list.csv`) and pictures (`DATA/Pictures/`) from a Google Cloud Storage bucket, which is not included here. It expects the following Streamlit secrets (`.streamlit/secrets.toml`):

```toml
OPENAI_API_KEY = "sk-..."       # used by the "Create a category" feature
# OPENAI_MODEL = "gpt-4o-mini"  # optional, defaults to gpt-4o-mini
ADMIN_PASSWORD = "..."          # unlocks the Manage tab (category deletion) and lifts the creation quota
# MAX_CATEGORIES_PER_DAY = 10   # optional, new categories allowed per day for all visitors together

[GS_CREDENTIALS]
GS_BUCKET_NAME = "your-bucket"
google_credentials_json = '{...service account JSON...}'
```

## License

This project is licensed under the MIT License.
