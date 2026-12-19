import os
import urllib.request
import ssl
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
INCART_DIR = os.path.join(DATA_DIR, "incart")
S3_BASE = "https://physionet-open.s3.amazonaws.com/incartdb/1.0.0/"

ctx = ssl._create_unverified_context()

def get_record_list():
    url = S3_BASE + "RECORDS"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, context=ctx) as resp:
        return [line.strip() for line in resp.read().decode("utf-8").splitlines() if line.strip()]

def download_file(filename, out_dir):
    target = os.path.join(out_dir, filename)
    if os.path.exists(target) and os.path.getsize(target) > 0:
        return True
    url = S3_BASE + filename
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, context=ctx) as resp, open(target, "wb") as out:
        out.write(resp.read())
    return True

def main():
    os.makedirs(INCART_DIR, exist_ok=True)
    records = get_record_list()
    print(f"[INCART] Found {len(records)} records on PhysioNet S3 mirror.")
    
    files_to_download = []
    for r in records:
        for ext in [".hea", ".dat", ".atr"]:
            fname = f"{r}{ext}"
            fpath = os.path.join(INCART_DIR, fname)
            if not os.path.exists(fpath) or os.path.getsize(fpath) == 0:
                files_to_download.append(fname)
                
    if not files_to_download:
        print("[INCART] All files already downloaded!")
        return

    print(f"[INCART] Downloading {len(files_to_download)} files to {INCART_DIR}...")
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(download_file, f, INCART_DIR): f for f in files_to_download}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Downloading INCART"):
            future.result()

    print("[INCART] Download successfully completed!")

if __name__ == "__main__":
    main()
