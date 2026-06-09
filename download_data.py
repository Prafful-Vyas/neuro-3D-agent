# download_data.py
import os
import urllib.request

# Create your uploads scan directory
os.makedirs("uploaded_scans", exist_ok=True)

# Public URL containing a structural test NIfTI 3D image provided by the Niivue / Slicer3D group
DATA_URL = "https://github.com/neurolabusc/niivue-images/raw/main/mni152.nii.gz"
DESTINATION = "uploaded_scans/brain_sample.nii.gz"

if not os.path.exists(DESTINATION):
    print("Downloading real 3D Brain NIfTI scan (~12MB)...")
    urllib.request.urlretrieve(DATA_URL, DESTINATION)
    print(f"Data saved successfully to: {DESTINATION}")
else:
    print("Sample data already exists.")
