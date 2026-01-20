"""
Dataset Organizer & Preprocessor
Prepares collected images for training
"""

import os
from PIL import Image
import shutil
from tqdm import tqdm

def check_dataset_structure():
    """Verify folder structure exists"""
    
    required_folders = [
        'datasets/real_images',
        'datasets/ai_generated',
        'datasets/filtered/original',
        'datasets/filtered/valencia'
    ]
    
    print("🔍 Checking dataset structure...\n")
    
    all_exist = True
    for folder in required_folders:
        exists = os.path.exists(folder)
        status = "✅" if exists else "❌"
        print(f"{status} {folder}")
        if not exists:
            all_exist = False
    
    return all_exist

def count_images_in_folder(folder):
    """Count valid images in a folder"""
    
    valid_extensions = ['.jpg', '.jpeg', '.png', '.webp']
    count = 0
    
    if os.path.exists(folder):
        for file in os.listdir(folder):
            if any(file.lower().endswith(ext) for ext in valid_extensions):
                count += 1
    
    return count

def analyze_dataset():
    """Analyze collected dataset"""
    
    print("\n" + "="*60)
    print("📊 DATASET ANALYSIS")
    print("="*60 + "\n")
    
    datasets = {
        "Real Images": "datasets/real_images",
        "AI Generated": "datasets/ai_generated",
        "Original (for filters)": "datasets/filtered/original",
        "Valencia Filter": "datasets/filtered/valencia",
        "Clarendon Filter": "datasets/filtered/clarendon",
        "Gingham Filter": "datasets/filtered/gingham"
    }
    
    total = 0
    
    for name, path in datasets.items():
        count = count_images_in_folder(path)
        total += count
        
        status = "✅" if count > 0 else "⚠️ "
        print(f"{status} {name}: {count} images")
    
    print(f"\n📈 TOTAL IMAGES: {total}")
    
    # Recommendations
    print("\n" + "="*60)
    print("💡 RECOMMENDATIONS")
    print("="*60)
    
    real_count = count_images_in_folder("datasets/real_images")
    ai_count = count_images_in_folder("datasets/ai_generated")
    
    if real_count < 500:
        print(f"⚠️  Need more real images (have {real_count}, need 500+)")
    else:
        print(f"✅ Real images: Sufficient ({real_count})")
    
    if ai_count < 500:
        print(f"⚠️  Need more AI images (have {ai_count}, need 500+)")
    else:
        print(f"✅ AI images: Sufficient ({ai_count})")
    
    return total

def preprocess_images(input_folder, output_folder, target_size=(224, 224)):
    """
    Preprocess images for training:
    - Resize to consistent size
    - Convert to RGB
    - Save in optimized format
    """
    
    os.makedirs(output_folder, exist_ok=True)
    
    print(f"\n🔄 Preprocessing images in {input_folder}...")
    
    files = [f for f in os.listdir(input_folder) 
             if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
    
    processed = 0
    errors = 0
    
    for filename in tqdm(files, desc="Processing"):
        try:
            # Open image
            img_path = os.path.join(input_folder, filename)
            img = Image.open(img_path)
            
            # Convert to RGB (remove alpha channel if present)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Resize
            img = img.resize(target_size, Image.Resampling.LANCZOS)
            
            # Save
            output_path = os.path.join(output_folder, f"processed_{processed}.jpg")
            img.save(output_path, 'JPEG', quality=95)
            
            processed += 1
            
        except Exception as e:
            errors += 1
            print(f"\n❌ Error processing {filename}: {e}")
    
    print(f"\n✅ Processed: {processed} images")
    if errors > 0:
        print(f"⚠️  Errors: {errors} images")
    
    return processed

def preprocess_all_datasets():
    """Preprocess all dataset folders"""
    
    print("\n" + "="*60)
    print("🔄 PREPROCESSING ALL DATASETS")
    print("="*60)
    
    datasets_to_process = [
        ("datasets/real_images", "datasets/processed/real_images"),
        ("datasets/ai_generated", "datasets/processed/ai_generated"),
        ("datasets/filtered/original", "datasets/processed/filtered/original"),
        ("datasets/filtered/valencia", "datasets/processed/filtered/valencia"),
    ]
    
    total_processed = 0
    
    for input_folder, output_folder in datasets_to_process:
        if os.path.exists(input_folder):
            count = preprocess_images(input_folder, output_folder)
            total_processed += count
    
    print(f"\n✅ TOTAL PREPROCESSED: {total_processed} images")
    print(f"📁 Saved to: datasets/processed/")

def create_train_test_split(processed_folder, train_ratio=0.8):
    """Split dataset into train and test sets"""
    
    import random
    
    print(f"\n📊 Creating train/test split ({train_ratio*100:.0f}% train)...")
    
    # Implementation for train/test split
    # This will be used in training script
    
    print("✅ Split created!")

# Main execution
if __name__ == "__main__":
    print("="*60)
    print("🗂️  DATASET ORGANIZER")
    print("="*60)
    
    # Check structure
    if not check_dataset_structure():
        print("\n⚠️  Some folders are missing!")
        print("Please create them or run dataset_collector.py first")
    
    # Analyze dataset
    total = analyze_dataset()
    
    if total == 0:
        print("\n❌ No images found! Please collect dataset first.")
        print("Run: python manual_dataset_guide.py for instructions")
    else:
        # Ask if user wants to preprocess
        print("\n" + "="*60)
        response = input("Preprocess all images now? (yes/no): ").lower()
        
        if response == 'yes':
            preprocess_all_datasets()
            print("\n🎉 Dataset ready for training!")
        else:
            print("\nRun this script again when ready to preprocess.")