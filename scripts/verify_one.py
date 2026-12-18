"""Run the full VerifyLens pipeline on one ID image and one selfie.

Usage (from the repo root):
    python scripts/verify_one.py <id_image> <selfie_image>
"""
import asyncio
import json
import sys
from pathlib import Path

from PIL import Image

# Make `src` importable when run as a script from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.api.pipeline import pipeline

async def main():
    if len(sys.argv) < 3:
        print("Usage: python scripts/verify_one.py <path_to_id_image> <path_to_selfie_image>")
        print("Example: python scripts/verify_one.py data/synthetic/sample_aadhaar.jpg data/synthetic/sample_selfie.jpg")
        sys.exit(1)
        
    id_path = sys.argv[1]
    selfie_path = sys.argv[2]
    
    print(f"Loading ID image: {id_path}")
    print(f"Loading Selfie image: {selfie_path}")
    
    try:
        id_image = Image.open(id_path).convert("RGB")
        selfie_image = Image.open(selfie_path).convert("RGB")
    except Exception as e:
        print(f"Error loading images: {e}")
        sys.exit(1)
        
    print("\nRunning VerifyLens Pipeline...")
    print("(The first run loads all models, which takes a while.)\n")
    
    result = await pipeline.run(id_image, selfie_image)
    
    print("="*50)
    print(" 🔎 VERIFYLENS KYC RESULTS")
    print("="*50)
    print(json.dumps(result, indent=2))
    
    print("\nVerdict:", result.get('verdict'))
    print("Face Match:", result.get('face_match'))

if __name__ == "__main__":
    asyncio.run(main())
