"""
================================================================================
📦 LOCAL EXTRACTION SCRIPT - Extract Files on Your Computer
================================================================================
This script extracts compressed files (.tar.gz, .zip, .tar, .rar) on your
local computer.

USAGE:
1. Save this script in the same folder as your compressed files
2. Update the paths below
3. Run: python extract_local.py

Or just double-click this file if Python is installed!
================================================================================
"""

import os
import tarfile
import zipfile
import time
import shutil
from pathlib import Path

# ================================================================================
# 🔧 CONFIGURATION - CHANGE THESE PATHS
# ================================================================================

# Where your compressed files are located
SOURCE_FOLDER = r"C:\Users\YourName\Downloads\BIMCV"  # Windows
# SOURCE_FOLDER = "/Users/YourName/Downloads/BIMCV"  # Mac/Linux

# Files to extract (list all your archive files)
FILES_TO_EXTRACT = [
    "covid19_posi_metadata.tar.gz",
    "covid19_posi_sessions_tsv.tar.gz",
    "covid19_posi_subjects_partaa.tar.gz"
]

# Where to save extracted files
DESTINATION_FOLDER = r"C:\Users\YourName\Downloads\BIMCV\extracted"  # Windows
# DESTINATION_FOLDER = "/Users/YourName/Downloads/BIMCV/extracted"  # Mac/Linux

# ================================================================================
# 📁 SETUP
# ================================================================================

print("=" * 80)
print("📦 LOCAL FILE EXTRACTION")
print("=" * 80)
print()

# Create destination folder if it doesn't exist
os.makedirs(DESTINATION_FOLDER, exist_ok=True)
print(f"✓ Destination folder ready: {DESTINATION_FOLDER}\n")

# ================================================================================
# 🔍 CHECK FILES
# ================================================================================

print("🔍 Checking files...\n")

valid_files = []

for filename in FILES_TO_EXTRACT:
    filepath = os.path.join(SOURCE_FOLDER, filename)
    
    if os.path.exists(filepath):
        size = os.path.getsize(filepath)
        size_mb = size / (1024 * 1024)
        size_gb = size / (1024 * 1024 * 1024)
        
        if size > 0:
            if size_gb >= 1:
                print(f"✓ {filename}: {size_gb:.2f} GB")
            else:
                print(f"✓ {filename}: {size_mb:.2f} MB")
            valid_files.append((filename, filepath))
        else:
            print(f"❌ {filename}: EMPTY FILE (0 bytes)")
    else:
        print(f"❌ {filename}: NOT FOUND")

print()
print(f"{'=' * 80}")
print(f"Found {len(valid_files)}/{len(FILES_TO_EXTRACT)} valid files")
print(f"{'=' * 80}\n")

if not valid_files:
    print("⚠️  No valid files to extract!")
    print("\nPlease check:")
    print("  1. SOURCE_FOLDER path is correct")
    print("  2. File names in FILES_TO_EXTRACT are correct")
    print("  3. Files actually exist and are not empty")
    input("\nPress Enter to exit...")
    exit()

# ================================================================================
# 📦 EXTRACTION FUNCTIONS
# ================================================================================

def extract_tar_gz(source_path, dest_path):
    """Extract .tar.gz files with progress"""
    print(f"   📦 Opening tar.gz archive...")
    
    with tarfile.open(source_path, 'r:gz') as tar:
        members = tar.getmembers()
        total = len(members)
        
        print(f"   📊 Total items in archive: {total:,}")
        print(f"   ⏳ Extracting...")
        
        extracted = 0
        for member in members:
            tar.extract(member, dest_path)
            extracted += 1
            
            # Show progress every 100 files or at the end
            if extracted % 100 == 0 or extracted == total:
                percent = (extracted * 100) // total
                print(f"      Progress: {extracted:,}/{total:,} ({percent}%)", end='\r')
        
        print(f"\n   ✓ Extracted {total:,} items")

def extract_zip(source_path, dest_path):
    """Extract .zip files with progress"""
    print(f"   📦 Opening zip archive...")
    
    with zipfile.ZipFile(source_path, 'r') as zip_ref:
        files = zip_ref.namelist()
        total = len(files)
        
        print(f"   📊 Total items in archive: {total:,}")
        print(f"   ⏳ Extracting...")
        
        for i, file in enumerate(files, 1):
            zip_ref.extract(file, dest_path)
            
            if i % 100 == 0 or i == total:
                percent = (i * 100) // total
                print(f"      Progress: {i:,}/{total:,} ({percent}%)", end='\r')
        
        print(f"\n   ✓ Extracted {total:,} items")

def extract_tar(source_path, dest_path):
    """Extract .tar files"""
    print(f"   📦 Opening tar archive...")
    with tarfile.open(source_path, 'r:') as tar:
        tar.extractall(dest_path)
    print(f"   ✓ Extraction complete")

# ================================================================================
# 🚀 EXTRACT FILES
# ================================================================================

print("=" * 80)
print("🚀 STARTING EXTRACTION")
print("=" * 80)
print()

successful = 0
failed = 0
total_time = 0

for i, (filename, filepath) in enumerate(valid_files, 1):
    print(f"[{i}/{len(valid_files)}] {filename}")
    print(f"   Source: {filepath}")
    print(f"   Destination: {DESTINATION_FOLDER}")
    
    start_time = time.time()
    
    try:
        # Determine file type and extract
        if filename.endswith('.tar.gz') or filename.endswith('.tgz'):
            extract_tar_gz(filepath, DESTINATION_FOLDER)
            
        elif filename.endswith('.zip'):
            extract_zip(filepath, DESTINATION_FOLDER)
            
        elif filename.endswith('.tar'):
            extract_tar(filepath, DESTINATION_FOLDER)
            
        else:
            print(f"   ❌ Unsupported file format: {filename}")
            failed += 1
            continue
        
        elapsed = time.time() - start_time
        total_time += elapsed
        
        if elapsed >= 60:
            print(f"   ⏱️  Time: {elapsed/60:.1f} minutes")
        else:
            print(f"   ⏱️  Time: {elapsed:.1f} seconds")
        
        successful += 1
        
    except Exception as e:
        print(f"   ❌ Error: {e}")
        failed += 1
    
    print()

# ================================================================================
# 📊 SUMMARY
# ================================================================================

print("=" * 80)
print("📊 EXTRACTION SUMMARY")
print("=" * 80)
print()

print(f"✓ Successfully extracted: {successful} file(s)")
if failed > 0:
    print(f"❌ Failed: {failed} file(s)")

if total_time >= 60:
    print(f"⏱️  Total time: {total_time/60:.1f} minutes")
else:
    print(f"⏱️  Total time: {total_time:.1f} seconds")

print()
print(f"📁 Extracted files location:")
print(f"   {DESTINATION_FOLDER}")

# ================================================================================
# 🔍 SHOW EXTRACTED CONTENTS
# ================================================================================

print()
print("=" * 80)
print("🔍 EXTRACTED CONTENTS")
print("=" * 80)
print()

try:
    items = os.listdir(DESTINATION_FOLDER)
    
    if items:
        print(f"Found {len(items)} top-level item(s):\n")
        
        for item in sorted(items)[:20]:  # Show first 20 items
            item_path = os.path.join(DESTINATION_FOLDER, item)
            
            if os.path.isdir(item_path):
                # Count files in folder
                file_count = sum(len(files) for _, _, files in os.walk(item_path))
                print(f"   📁 {item}/ ({file_count:,} files)")
            else:
                # Show file size
                size = os.path.getsize(item_path) / (1024 * 1024)
                print(f"   📄 {item} ({size:.2f} MB)")
        
        if len(items) > 20:
            print(f"\n   ... and {len(items) - 20} more items")
        
        # Total size
        total_size = sum(
            os.path.getsize(os.path.join(dirpath, filename))
            for dirpath, _, filenames in os.walk(DESTINATION_FOLDER)
            for filename in filenames
        )
        total_size_gb = total_size / (1024**3)
        
        total_files = sum(
            len(files) for _, _, files in os.walk(DESTINATION_FOLDER)
        )
        
        print()
        print(f"📊 Statistics:")
        print(f"   Total files: {total_files:,}")
        print(f"   Total size: {total_size_gb:.2f} GB")
        
    else:
        print("⚠️  Destination folder is empty!")
        
except Exception as e:
    print(f"❌ Error listing contents: {e}")

# ================================================================================
# ✅ DONE
# ================================================================================

print()
print("=" * 80)
print("✅ EXTRACTION COMPLETE!")
print("=" * 80)
print()
print("You can now:")
print(f"  1. Open the folder: {DESTINATION_FOLDER}")
print(f"  2. View the extracted files")
print(f"  3. Use them for your analysis")
print()

input("Press Enter to exit...")