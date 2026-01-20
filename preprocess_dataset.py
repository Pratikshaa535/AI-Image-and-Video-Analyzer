"""
Dataset Preprocessing
Prepares collected data for training
"""

import os
import shutil
from PIL import Image
import numpy as np
from tqdm import tqdm
import random
import json

class DatasetPreprocessor:
    """Preprocess and organize dataset for training"""
    
    def __init__(self, raw_path="datasets", processed_path="datasets_processed"):
        self.raw_path = raw_path
        self.processed_path = processed_path
    
    def preprocess_all(self, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
        """
        Complete preprocessing pipeline
        """
        
        print("="*70)
        print("🔄 DATASET PREPROCESSING")
        print("="*70)
        
        # Step 1: Verify source data
        print("\n📊 Step 1: Verifying source data...")
        if not self.verify_source_data():
            print("❌ Source data verification failed!")
            return False
        
        # Step 2: Clean and validate images
        print("\n🧹 Step 2: Cleaning and validating images...")
        self.clean_images()
        
        # Step 3: Resize and normalize
        print("\n📐 Step 3: Resizing and normalizing images...")
        self.resize_and_normalize()
        
        # Step 4: Split into train/val/test
        print("\n✂️ Step 4: Splitting into train/val/test...")
        self.split_dataset(train_ratio, val_ratio, test_ratio)
        
        # Step 5: Generate statistics
        print("\n📈 Step 5: Generating statistics...")
        stats = self.generate_statistics()
        
        # Save statistics
        with open(os.path.join(self.processed_path, 'dataset_stats.json'), 'w') as f:
            json.dump(stats, f, indent=2)
        
        print("\n" + "="*70)
        print("✅ PREPROCESSING COMPLETE!")
        print("="*70)
        print(f"\n📁 Processed data saved to: {os.path.abspath(self.processed_path)}")
        
        return True
    
    def verify_source_data(self):
        """Verify that source data exists and is valid"""
        
        required_folders = [
            'real_images',
            'ai_generated'
        ]
        
        all_exist = True
        
        for folder in required_folders:
            path = os.path.join(self.raw_path, folder)
            
            if not os.path.exists(path):
                print(f"❌ Missing: {folder}")
                all_exist = False
                continue
            
            count = len([f for f in os.listdir(path) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            
            if count == 0:
                print(f"❌ Empty: {folder}")
                all_exist = False
            else:
                print(f"✅ {folder}: {count} images")
        
        return all_exist
    
    def clean_images(self):
        """Remove corrupted or invalid images"""
        
        folders = ['real_images', 'ai_generated']
        
        total_removed = 0
        
        for folder in folders:
            source_path = os.path.join(self.raw_path, folder)
            
            if not os.path.exists(source_path):
                continue
            
            files = [f for f in os.listdir(source_path) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            removed = 0
            
            for filename in tqdm(files, desc=f"Cleaning {folder}"):
                filepath = os.path.join(source_path, filename)
                
                try:
                    # Try to open and verify
                    img = Image.open(filepath)
                    img.verify()
                    
                    # Reopen for further checks
                    img = Image.open(filepath)
                    
                    # Check if image is too small
                    if img.size[0] < 100 or img.size[1] < 100:
                        os.remove(filepath)
                        removed += 1
                        continue
                    
                    # Check if image is corrupted
                    img.load()
                
                except Exception as e:
                    # Remove corrupted image
                    os.remove(filepath)
                    removed += 1
            
            total_removed += removed
            print(f"  Removed {removed} invalid images from {folder}")
        
        print(f"\n✅ Total removed: {total_removed} images")
    
    def resize_and_normalize(self, target_size=(224, 224)):
        """Resize all images to consistent size"""
        
        folders = ['real_images', 'ai_generated']
        
        for folder in folders:
            source_path = os.path.join(self.raw_path, folder)
            dest_path = os.path.join(self.processed_path, 'temp', folder)
            
            os.makedirs(dest_path, exist_ok=True)
            
            if not os.path.exists(source_path):
                continue
            
            files = [f for f in os.listdir(source_path) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            for filename in tqdm(files, desc=f"Resizing {folder}"):
                try:
                    img = Image.open(os.path.join(source_path, filename))
                    
                    # Convert to RGB
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                    
                    # Resize
                    img = img.resize(target_size, Image.Resampling.LANCZOS)
                    
                    # Save
                    img.save(os.path.join(dest_path, filename), 'JPEG', quality=95)
                
                except Exception as e:
                    print(f"  ⚠️ Error with {filename}: {e}")
    
    def split_dataset(self, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
        """Split dataset into train/validation/test sets"""
        
        # Create directories
        splits = ['train', 'val', 'test']
        categories = ['real', 'ai']
        
        for split in splits:
            for category in categories:
                os.makedirs(os.path.join(self.processed_path, split, category), exist_ok=True)
        
        # Process each category
        for category in categories:
            source_folder = 'real_images' if category == 'real' else 'ai_generated'
            temp_path = os.path.join(self.processed_path, 'temp', source_folder)
            
            if not os.path.exists(temp_path):
                continue
            
            # Get all files
            files = [f for f in os.listdir(temp_path) 
                    if f.lower().endswith(('.jpg', '.jpeg'))]
            
            # Shuffle
            random.shuffle(files)
            
            # Calculate split indices
            total = len(files)
            train_end = int(total * train_ratio)
            val_end = train_end + int(total * val_ratio)
            
            # Split files
            train_files = files[:train_end]
            val_files = files[train_end:val_end]
            test_files = files[val_end:]
            
            # Copy to respective folders
            for f in tqdm(train_files, desc=f"Train {category}"):
                shutil.copy(
                    os.path.join(temp_path, f),
                    os.path.join(self.processed_path, 'train', category, f)
                )
            
            for f in tqdm(val_files, desc=f"Val {category}"):
                shutil.copy(
                    os.path.join(temp_path, f),
                    os.path.join(self.processed_path, 'val', category, f)
                )
            
            for f in tqdm(test_files, desc=f"Test {category}"):
                shutil.copy(
                    os.path.join(temp_path, f),
                    os.path.join(self.processed_path, 'test', category, f)
                )
            
            print(f"\n{category.upper()}:")
            print(f"  Train: {len(train_files)}")
            print(f"  Val: {len(val_files)}")
            print(f"  Test: {len(test_files)}")
        
        # Clean up temp folder
        shutil.rmtree(os.path.join(self.processed_path, 'temp'))
    
    def generate_statistics(self):
        """Generate dataset statistics"""
        
        stats = {
            'train': {'real': 0, 'ai': 0},
            'val': {'real': 0, 'ai': 0},
            'test': {'real': 0, 'ai': 0},
            'total': 0
        }
        
        for split in ['train', 'val', 'test']:
            for category in ['real', 'ai']:
                path = os.path.join(self.processed_path, split, category)
                count = len([f for f in os.listdir(path) 
                            if f.lower().endswith(('.jpg', '.jpeg'))]) if os.path.exists(path) else 0
                stats[split][category] = count
                stats['total'] += count
        
        print("\n📊 Dataset Statistics:")
        print("="*50)
        for split in ['train', 'val', 'test']:
            real = stats[split]['real']
            ai = stats[split]['ai']
            total = real + ai
            print(f"{split.upper():5} - Real: {real:4} | AI: {ai:4} | Total: {total:4}")
        print("="*50)
        print(f"TOTAL: {stats['total']} images")
        
        return stats

# ============================================
# MAIN EXECUTION
# ============================================

if __name__ == "__main__":
    print("="*70)
    print("🔄 DATASET PREPROCESSOR")
    print("="*70)
    
    preprocessor = DatasetPreprocessor()
    
    print("\n📋 This will:")
    print("1. Verify source data")
    print("2. Clean corrupted images")
    print("3. Resize to 224x224")
    print("4. Split into train (70%), val (15%), test (15%)")
    print("5. Generate statistics")
    
    proceed = input("\nProceed? (yes/no): ").lower()
    
    if proceed == 'yes':
        success = preprocessor.preprocess_all()
        
        if success:
            print("\n✅ Dataset ready for training!")
            print("\nNext: Run 'python train_ai_detector.py'")
        else:
            print("\n❌ Preprocessing failed. Check your dataset.")
    else:
        print("Cancelled.")