#!/usr/bin/env python3
"""
Download large files from Google Drive (bypasses virus scan warning).

Usage:
    python3 tools/download_gdrive.py <file_id> <destination_path>

Example:
    python3 tools/download_gdrive.py 1t47lNF4H3WhSsAqgsl9lSLIeO0p6n8p4 data/OpenLane-V2/subset_A_info.tar
"""

import sys
import os
import requests


def download_from_gdrive(file_id: str, destination: str):
    session = requests.Session()
    base_url = "https://drive.google.com/uc"

    # Step 1: request the download — gets virus scan page for large files
    params = {"export": "download", "id": file_id}
    response = session.get(base_url, params=params, stream=True)

    # Step 2: check for confirmation token in cookies
    token = None
    for key, value in response.cookies.items():
        if key.startswith("download_warning"):
            token = value
            break

    # Step 3: if no cookie token, try parsing the HTML confirm page
    if token is None:
        import re
        content = response.text
        # Look for uuid in the form
        uuid_match = re.search(r'name="uuid" value="([^"]+)"', content)
        if uuid_match:
            uuid_val = uuid_match.group(1)
            # Use the usercontent URL directly
            dl_url = (
                f"https://drive.usercontent.google.com/download"
                f"?id={file_id}&export=download&confirm=t&uuid={uuid_val}"
            )
            response = session.get(dl_url, stream=True)
        else:
            # Try with confirm=t
            params["confirm"] = "t"
            response = session.get(base_url, params=params, stream=True)
    else:
        params["confirm"] = token
        response = session.get(base_url, params=params, stream=True)

    # Check if we actually got data (not HTML)
    content_type = response.headers.get("Content-Type", "")
    if "text/html" in content_type:
        print(f"ERROR: Got HTML response instead of data. Content-Type: {content_type}")
        print("Google Drive may require browser-based download for this file.")
        print(f"\nManual download URL:")
        print(f"  https://drive.google.com/uc?export=download&id={file_id}")
        sys.exit(1)

    # Step 4: stream to file
    total_size = int(response.headers.get("Content-Length", 0))
    os.makedirs(os.path.dirname(os.path.abspath(destination)), exist_ok=True)

    print(f"Downloading to: {destination}")
    if total_size > 0:
        print(f"Total size: {total_size / 1024 / 1024 / 1024:.2f} GB")

    downloaded = 0
    chunk_size = 32 * 1024 * 1024  # 32MB chunks
    with open(destination, "wb") as f:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    pct = downloaded / total_size * 100
                    dl_gb = downloaded / 1024 / 1024 / 1024
                    tot_gb = total_size / 1024 / 1024 / 1024
                    print(
                        f"\r  {dl_gb:.2f} / {tot_gb:.2f} GB  ({pct:.1f}%)",
                        end="", flush=True,
                    )
                else:
                    dl_mb = downloaded / 1024 / 1024
                    print(f"\r  {dl_mb:.0f} MB downloaded", end="", flush=True)

    print(f"\nDone! Saved to {destination} ({downloaded / 1024 / 1024 / 1024:.2f} GB)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)

    file_id = sys.argv[1]
    destination = sys.argv[2]
    download_from_gdrive(file_id, destination)
