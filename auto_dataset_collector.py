"""
Automatic Dataset Collector
Downloads images from multiple sources automatically
"""

import os
import requests
from PIL import Image
from io import BytesIO
import time
from tqdm import tqdm
import random
import replicate

# Import API keys
try:
    from api_keys import UNSPLASH_ACCESS_KEY, PEXELS_API_KEY, REPLICATE_API_TOKEN
except ImportError:
    print("❌ Error: api_keys.py not found!")
    print("Please create api_keys.py with your API keys")
    exit()

class DatasetCollector:
    """Automatic dataset collection from multiple sources"""
    
    def __init__(self, base_path="datasets"):
        self.base_path = base_path
        self.unsplash_key = UNSPLASH_ACCESS_KEY
        self.pexels_key = PEXELS_API_KEY
        self.replicate_token = REPLICATE_API_TOKEN
        
        # Set Replicate API token
        os.environ["REPLICATE_API_TOKEN"] = self.replicate_token
        
        self.create_folders()
    
    def create_folders(self):
        """Create folder structure"""
        
        folders = [
            f"{self.base_path}/real_images",
            f"{self.base_path}/ai_generated",
            f"{self.base_path}/filtered/original",
            f"{self.base_path}/filtered/valencia",
            f"{self.base_path}/filtered/clarendon",
            f"{self.base_path}/filtered/gingham",
            f"{self.base_path}/filtered/juno",
            f"{self.base_path}/filtered/lark"
        ]
        
        for folder in folders:
            os.makedirs(folder, exist_ok=True)
        
        print(f"✅ Folders created at: {os.path.abspath(self.base_path)}")
    
    # ============================================
    # REAL IMAGES FROM UNSPLASH
    # ============================================
    
    def download_from_unsplash(self, query, count=100, folder="real_images"):
        """
        Download real images from Unsplash
        Free tier: 50 requests/hour
        """
        
        print(f"\n📥 Downloading {count} images from Unsplash...")
        print(f"   Query: '{query}'")
        
        downloaded = 0
        errors = 0
        
        dest_folder = os.path.join(self.base_path, folder)
        
        # Unsplash returns max 30 per page
        per_page = 30
        pages_needed = (count + per_page - 1) // per_page
        
        for page in range(1, pages_needed + 1):
            try:
                url = f"https://api.unsplash.com/search/photos"
                params = {
                    'query': query,
                    'page': page,
                    'per_page': per_page,
                    'client_id': self.unsplash_key
                }
                
                response = requests.get(url, params=params)
                
                if response.status_code == 200:
                    data = response.json()
                    photos = data['results']
                    
                    for photo in tqdm(photos, desc=f"Page {page}"):
                        if downloaded >= count:
                            break
                        
                        try:
                            # Get the regular size image URL
                            img_url = photo['urls']['regular']
                            
                            # Download image
                            img_response = requests.get(img_url, timeout=10)
                            img = Image.open(BytesIO(img_response.content))
                            
                            # Convert to RGB if needed
                            if img.mode != 'RGB':
                                img = img.convert('RGB')
                            
                            # Save
                            filename = f"{query}_{downloaded:04d}.jpg"
                            img.save(os.path.join(dest_folder, filename), 'JPEG', quality=95)
                            
                            downloaded += 1
                        
                        except Exception as e:
                            errors += 1
                            if errors <= 3:
                                print(f"  ⚠️ Error downloading image: {e}")
                        
                        # Rate limiting
                        time.sleep(0.5)
                
                elif response.status_code == 403:
                    print(f"  ❌ Rate limit exceeded. Wait and try again later.")
                    break
                
                else:
                    print(f"  ❌ Error: Status code {response.status_code}")
                    break
                
                # Rate limiting between pages
                time.sleep(2)
            
            except Exception as e:
                print(f"  ❌ Page {page} error: {e}")
        
        print(f"\n✅ Downloaded: {downloaded} images")
        print(f"⚠️  Errors: {errors}")
        
        return downloaded
    
    # ============================================
    # REAL IMAGES FROM PEXELS
    # ============================================
    
    def download_from_pexels(self, query, count=100, folder="real_images"):
        """
        Download real images from Pexels
        Free tier: Unlimited with attribution
        """
        
        print(f"\n📥 Downloading {count} images from Pexels...")
        print(f"   Query: '{query}'")
        
        downloaded = 0
        errors = 0
        
        dest_folder = os.path.join(self.base_path, folder)
        
        headers = {"Authorization": self.pexels_key}
        
        # Pexels returns max 80 per page
        per_page = 80
        pages_needed = (count + per_page - 1) // per_page
        
        for page in range(1, pages_needed + 1):
            try:
                url = f"https://api.pexels.com/v1/search"
                params = {
                    'query': query,
                    'page': page,
                    'per_page': per_page
                }
                
                response = requests.get(url, headers=headers, params=params)
                
                if response.status_code == 200:
                    data = response.json()
                    photos = data['photos']
                    
                    for photo in tqdm(photos, desc=f"Page {page}"):
                        if downloaded >= count:
                            break
                        
                        try:
                            # Get large image URL
                            img_url = photo['src']['large']
                            
                            # Download
                            img_response = requests.get(img_url, timeout=10)
                            img = Image.open(BytesIO(img_response.content))
                            
                            # Convert to RGB
                            if img.mode != 'RGB':
                                img = img.convert('RGB')
                            
                            # Save
                            filename = f"pexels_{query}_{downloaded:04d}.jpg"
                            img.save(os.path.join(dest_folder, filename), 'JPEG', quality=95)
                            
                            downloaded += 1
                        
                        except Exception as e:
                            errors += 1
                            if errors <= 3:
                                print(f"  ⚠️ Error: {e}")
                        
                        time.sleep(0.3)
                
                else:
                    print(f"  ❌ Error: Status code {response.status_code}")
                    break
                
                time.sleep(1)
            
            except Exception as e:
                print(f"  ❌ Page {page} error: {e}")
        
        print(f"\n✅ Downloaded: {downloaded} images")
        print(f"⚠️  Errors: {errors}")
        
        return downloaded
    
    # ============================================
    # AI-GENERATED IMAGES
    # ============================================
    
    def generate_ai_images(self, count=100):
        """
        Generate AI images using Replicate API
        Uses Stable Diffusion
        """
        
        print(f"\n🤖 Generating {count} AI images using Stable Diffusion...")
        
        dest_folder = os.path.join(self.base_path, "ai_generated")
        
        # Diverse prompts for variety
        prompts = [
            "portrait of a person, professional photography",
            "landscape with mountains and lake, scenic view",
            "modern architecture, futuristic building",
            "food photography, gourmet meal",
            "nature scene with waterfall",
            "urban city street at night",
            "abstract art, colorful patterns",
            "animal in natural habitat",
            "vintage car on highway",
            "interior design, modern living room",
            "beach sunset with palm trees",
            "forest path with sunlight",
            "space scene with planets",
            "flowers in a garden",
            "technology and gadgets"
        ]
        
        generated = 0
        errors = 0
        
        for i in tqdm(range(count), desc="Generating AI images"):
            try:
                # Pick random prompt
                prompt = random.choice(prompts)
                
                # Generate image using Stable Diffusion
                output = replicate.run(
                    "stability-ai/sdxl:39ed52f2a78e934b3ba6e2a89f5b1c712de7dfea535525255b1aa35c5565e08b",
                    input={"prompt": prompt}
                )
                
                # Download generated image
                if output and len(output) > 0:
                    img_url = output[0]
                    img_response = requests.get(img_url, timeout=15)
                    img = Image.open(BytesIO(img_response.content))
                    
                    # Convert to RGB
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                    
                    # Save
                    filename = f"ai_{generated:04d}.jpg"
                    img.save(os.path.join(dest_folder, filename), 'JPEG', quality=95)
                    
                    generated += 1
                else:
                    errors += 1
                
                # Rate limiting (Replicate has limits)
                time.sleep(2)
            
            except Exception as e:
                errors += 1
                if errors <= 5:
                    print(f"\n  ⚠️ Error generating image {i+1}: {e}")
                
                time.sleep(3)
        
        print(f"\n✅ Generated: {generated} AI images")
        print(f"⚠️  Errors: {errors}")
        
        return generated
    
    # ============================================
    # APPLY FILTERS (Create Filtered Dataset)
    # ============================================
    
    def apply_filters_to_images(self, count=200):
        """
        Take images and apply various filters
        This creates the filtered dataset
        """
        
        print(f"\n🎨 Creating filtered images...")
        
        # Get source images (from real_images)
        source_folder = os.path.join(self.base_path, "real_images")
        source_images = [f for f in os.listdir(source_folder) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if len(source_images) == 0:
            print("❌ No source images found! Download real images first.")
            return 0
        
        # Limit to requested count
        source_images = source_images[:count]
        
        # Copy originals to 'original' folder
        original_folder = os.path.join(self.base_path, "filtered/original")
        for img_name in tqdm(source_images, desc="Copying originals"):
            src = os.path.join(source_folder, img_name)
            dst = os.path.join(original_folder, img_name)
            
            try:
                img = Image.open(src)
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                img.save(dst, 'JPEG', quality=95)
            except Exception as e:
                print(f"  ⚠️ Error with {img_name}: {e}")
        
        # Apply filters
        filters = {
            'valencia': self._apply_valencia,
            'clarendon': self._apply_clarendon,
            'gingham': self._apply_gingham,
            'juno': self._apply_juno,
            'lark': self._apply_lark
        }
        
        for filter_name, filter_func in filters.items():
            print(f"\n  Applying {filter_name} filter...")
            filter_folder = os.path.join(self.base_path, f"filtered/{filter_name}")
            
            for img_name in tqdm(source_images, desc=f"{filter_name}"):
                try:
                    src = os.path.join(original_folder, img_name)
                    img = Image.open(src)
                    
                    # Apply filter
                    filtered_img = filter_func(img)
                    
                    # Save
                    dst = os.path.join(filter_folder, img_name)
                    filtered_img.save(dst, 'JPEG', quality=95)
                
                except Exception as e:
                    print(f"  ⚠️ Error: {e}")
        
        print(f"\n✅ Created filtered images for {len(source_images)} originals")
        return len(source_images)
    
    # ============================================
    # FILTER IMPLEMENTATIONS
    # ============================================
    
    def _apply_valencia(self, img):
        """Apply Valencia-like filter"""
        from PIL import ImageEnhance
        
        # Increase warmth
        enhancer = ImageEnhance.Color(img)
        img = enhancer.enhance(1.2)
        
        # Increase brightness
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(1.1)
        
        # Slight fade
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(0.95)
        
        return img
    
    def _apply_clarendon(self, img):
        """Apply Clarendon-like filter"""
        from PIL import ImageEnhance
        
        # High contrast
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(1.3)
        
        # Increase saturation
        enhancer = ImageEnhance.Color(img)
        img = enhancer.enhance(1.15)
        
        # Slight brightness
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(1.05)
        
        return img
    
    def _apply_gingham(self, img):
        """Apply Gingham-like filter"""
        from PIL import ImageEnhance
        
        # Desaturate slightly
        enhancer = ImageEnhance.Color(img)
        img = enhancer.enhance(0.85)
        
        # Increase brightness
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(1.1)
        
        return img
    
    def _apply_juno(self, img):
        """Apply Juno-like filter"""
        from PIL import ImageEnhance
        
        # Warm tone
        enhancer = ImageEnhance.Color(img)
        img = enhancer.enhance(1.25)
        
        # Increase contrast
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(1.15)
        
        return img
    
    def _apply_lark(self, img):
        """Apply Lark-like filter"""
        from PIL import ImageEnhance
        
        # Brighten
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(1.15)
        
        # Slight desaturation
        enhancer = ImageEnhance.Color(img)
        img = enhancer.enhance(0.9)
        
        return img
    
    # ============================================
    # MAIN COLLECTION WORKFLOW
    # ============================================
    
    def collect_complete_dataset(self, 
                                  real_count=500, 
                                  ai_count=500, 
                                  filtered_count=200):
        """
        Collect complete dataset automatically
        """
        
        print("="*70)
        print("🚀 AUTOMATIC DATASET COLLECTION")
        print("="*70)
        
        print(f"\nTarget:")
        print(f"  - Real images: {real_count}")
        print(f"  - AI images: {ai_count}")
        print(f"  - Filtered pairs: {filtered_count}")
        
        input("\nPress Enter to start collection (this will take 1-2 hours)...")
        
        # Step 1: Collect real images from multiple sources
        print("\n" + "="*70)
        print("STEP 1: Collecting Real Images")
        print("="*70)
        
        categories = ['portrait', 'landscape', 'food', 'architecture', 'nature']
        images_per_category = real_count // len(categories)
        
        for category in categories:
            print(f"\n--- Downloading {category} images ---")
            
            # Try Unsplash first
            try:
                self.download_from_unsplash(category, images_per_category // 2)
            except Exception as e:
                print(f"Unsplash error: {e}")
            
            # Then Pexels
            try:
                self.download_from_pexels(category, images_per_category // 2)
            except Exception as e:
                print(f"Pexels error: {e}")
            
            time.sleep(5)  # Rate limiting between categories
        
        # Step 2: Generate AI images
        print("\n" + "="*70)
        print("STEP 2: Generating AI Images")
        print("="*70)
        
        try:
            self.generate_ai_images(ai_count)
        except Exception as e:
            print(f"❌ AI generation error: {e}")
            print("You can skip this and use AI images from other sources")
        
        # Step 3: Create filtered dataset
        print("\n" + "="*70)
        print("STEP 3: Creating Filtered Images")
        print("="*70)
        
        self.apply_filters_to_images(filtered_count)
        
        # Final report
        self.print_dataset_summary()
        
        print("\n" + "="*70)
        print("✅ DATASET COLLECTION COMPLETE!")
        print("="*70)
    
    def print_dataset_summary(self):
        """Print summary of collected dataset"""
        
        print("\n" + "="*70)
        print("📊 DATASET SUMMARY")
        print("="*70)
        
        folders = {
            'Real Images': 'real_images',
            'AI Generated': 'ai_generated',
            'Original (Unfiltered)': 'filtered/original',
            'Valencia Filter': 'filtered/valencia',
            'Clarendon Filter': 'filtered/clarendon',
            'Gingham Filter': 'filtered/gingham',
            'Juno Filter': 'filtered/juno',
            'Lark Filter': 'filtered/lark'
        }
        
        total = 0
        for name, folder in folders.items():
            path = os.path.join(self.base_path, folder)
            count = len([f for f in os.listdir(path) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))]) if os.path.exists(path) else 0
            total += count
            status = "✅" if count > 0 else "❌"
            print(f"{status} {name}: {count} images")
        
        print(f"\n📈 TOTAL: {total} images")
        print(f"📁 Location: {os.path.abspath(self.base_path)}")

# ============================================
# MAIN EXECUTION
# ============================================

if __name__ == "__main__":
    print("="*70)
    print("🤖 AUTOMATIC DATASET COLLECTOR")
    print("="*70)
    
    # Check API keys first
    from api_keys import check_api_keys
    if not check_api_keys():
        print("\n❌ Please set up your API keys first!")
        exit()
    
    # Create collector
    collector = DatasetCollector()
    
    # Menu
    print("\n📋 What would you like to do?")
    print("1. Collect COMPLETE dataset (500 real + 500 AI + 200 filtered)")
    print("2. Collect SMALL dataset for testing (100 real + 100 AI + 50 filtered)")
    print("3. Only collect real images")
    print("4. Only generate AI images")
    print("5. Only create filtered images")
    print("6. Custom amounts")
    
    choice = input("\nEnter choice (1-6): ").strip()
    
    if choice == '1':
        collector.collect_complete_dataset(500, 500, 200)
    
    elif choice == '2':
        collector.collect_complete_dataset(100, 100, 50)
    
    elif choice == '3':
        count = int(input("How many real images? "))
        collector.download_from_unsplash('portrait', count//2)
        collector.download_from_pexels('landscape', count//2)
    
    elif choice == '4':
        count = int(input("How many AI images? "))
        collector.generate_ai_images(count)
    
    elif choice == '5':
        count = int(input("How many filtered pairs? "))
        collector.apply_filters_to_images(count)
    
    elif choice == '6':
        real = int(input("Real images: "))
        ai = int(input("AI images: "))
        filtered = int(input("Filtered pairs: "))
        collector.collect_complete_dataset(real, ai, filtered)
    
    else:
        print("Invalid choice!")
    
    print("\n✅ All done! Check the 'datasets' folder.")

