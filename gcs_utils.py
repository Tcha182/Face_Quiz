import streamlit as st
from google.oauth2 import service_account
from google.cloud import storage
from io import BytesIO
import json

@st.cache_resource
def initialize_client():
    """Create the GCS client once and reuse it across reruns and threads."""
    credentials_json = st.secrets["GS_CREDENTIALS"]["google_credentials_json"]
    credentials = service_account.Credentials.from_service_account_info(json.loads(credentials_json))
    return storage.Client(credentials=credentials)

def upload_to_gcs(bucket_name, source_file_name, destination_blob_name, timeout=600):
    """Uploads a local file to the GCS bucket with an adjustable timeout."""
    client = initialize_client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(destination_blob_name)

    # Setting a higher timeout to handle larger files
    blob.upload_from_filename(source_file_name, timeout=timeout)

def upload_bytes_to_gcs(bucket_name, destination_blob_name, data, content_type="application/octet-stream", timeout=300):
    """Uploads in-memory bytes to the GCS bucket."""
    client = initialize_client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(destination_blob_name)
    blob.upload_from_string(data, content_type=content_type, timeout=timeout)

def download_from_gcs(bucket_name, blob_name):
    """Downloads a file from GCS and returns it as a BytesIO object."""
    client = initialize_client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_name)

    data = BytesIO()
    blob.download_to_file(data)
    data.seek(0)  # Rewind the file pointer for reading
    return data

def download_with_generation(bucket_name, blob_name):
    """Downloads a file and returns (bytes, generation).

    The generation identifies this exact version of the file; pass it to
    upload_if_unchanged to detect writes made by someone else in between."""
    client = initialize_client()
    blob = client.bucket(bucket_name).get_blob(blob_name)
    if blob is None:
        raise FileNotFoundError(f"{blob_name} does not exist in the bucket")
    generation = blob.generation
    return blob.download_as_bytes(if_generation_match=generation), generation

def upload_if_unchanged(bucket_name, blob_name, data, generation, content_type="application/octet-stream", timeout=300):
    """Uploads bytes only if the file is still at the given generation.

    Raises google.api_core.exceptions.PreconditionFailed otherwise."""
    client = initialize_client()
    blob = client.bucket(bucket_name).blob(blob_name)
    blob.upload_from_string(data, content_type=content_type, timeout=timeout, if_generation_match=generation)

def delete_from_gcs(bucket_name, blob_name):
    """Deletes a file from GCS. Missing files are ignored."""
    client = initialize_client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_name)
    if blob.exists():
        blob.delete()

def file_exists_in_gcs(bucket_name, blob_name):
    """Checks if a file exists in GCS."""
    client = initialize_client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_name)
    return blob.exists()

def list_files_in_gcs(bucket_name, prefix=None):
    """Lists all files in a given bucket with an optional prefix."""
    client = initialize_client()
    bucket = client.bucket(bucket_name)
    blobs = bucket.list_blobs(prefix=prefix)
    return [blob.name for blob in blobs]
