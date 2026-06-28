"""
DOWNLOAD NinaPro DB7
====================
NinaPro DB7: 22 subjects, 12 EMG channels (8 forearm + 2 forearm muscles + 2 upper arm biceps/triceps)
Plus: accelerometer, gyroscope, magnetometer (IMU) data = truly multi-site + multi-modal

Direct download from ninapro.hevs.ch (no registration required)
"""

import os
import urllib.request
import sys

# =========================
# CONFIGURATION
# =========================
DB7_BASE_URL = "https://ninapro.hevs.ch/files/DB7_Preproc/"
N_SUBJECTS = 22
OUTPUT_DIR = os.path.join("data", "raw", "ninapro_db7")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("DOWNLOADING NinaPro DB7")
print("=" * 60)
print(f"Source: {DB7_BASE_URL}")
print(f"Subjects: {N_SUBJECTS}")
print(f"Output: {OUTPUT_DIR}")
print()
print("DB7 contains:")
print("  - 12 EMG channels:")
print("    Ch 1-8:  Forearm (ring around radio-humeral joint)")
print("    Ch 9-10: Forearm (flexor/extensor digitorum)")
print("    Ch 11:   BICEPS BRACHII (upper arm)")
print("    Ch 12:   TRICEPS BRACHII (upper arm)")
print("  - 36 accelerometer columns (3-axis × 12 sensors)")
print("  - 36 gyroscope columns (3-axis × 12 sensors)")
print("  - 36 magnetometer columns (3-axis × 12 sensors)")
print()

# =========================
# DOWNLOAD
# =========================
def download_with_progress(url, filepath):
    """Download a file with progress indicator."""
    def reporthook(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, downloaded * 100 / total_size)
            mb = downloaded / (1024 * 1024)
            total_mb = total_size / (1024 * 1024)
            sys.stdout.write(f"\r  {mb:.1f}/{total_mb:.1f} MB ({pct:.0f}%)")
        else:
            mb = downloaded / (1024 * 1024)
            sys.stdout.write(f"\r  {mb:.1f} MB")
        sys.stdout.flush()
    
    urllib.request.urlretrieve(url, filepath, reporthook)
    print()  # newline after progress


downloaded = 0
skipped = 0
failed = 0

for i in range(1, N_SUBJECTS + 1):
    filename = f"Subject_{i}.zip"
    url = DB7_BASE_URL + filename
    filepath = os.path.join(OUTPUT_DIR, filename)
    
    # Skip if already downloaded
    if os.path.exists(filepath) and os.path.getsize(filepath) > 1000:
        print(f"[SKIP] Subject {i:2d} (already exists)")
        skipped += 1
        continue
    
    print(f"[DOWN] Subject {i:2d}: {url}")
    try:
        download_with_progress(url, filepath)
        downloaded += 1
        print(f"  ✅ Saved: {filepath}")
    except Exception as e:
        failed += 1
        print(f"  ❌ Failed: {e}")

print()
print("=" * 60)
print("DOWNLOAD COMPLETE")
print("=" * 60)
print(f"  Downloaded: {downloaded}")
print(f"  Skipped:    {skipped}")
print(f"  Failed:     {failed}")
print(f"  Location:   {OUTPUT_DIR}")
print("=" * 60)

if downloaded + skipped > 0:
    print()
    print("NEXT STEP: Run 'python explore_db7.py' to explore the data")
