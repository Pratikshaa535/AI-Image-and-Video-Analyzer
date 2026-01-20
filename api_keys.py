"""
API Keys Configuration (Updated for Hugging Face)
IMPORTANT: Never share this file or commit it to GitHub!
"""

# Unsplash API (for real images)
UNSPLASH_ACCESS_KEY = "zORNH5Inx75lIhFrceB7PLgbdRqsK240XJDXZpcUs78"


# Pexels API (for real images)
PEXELS_API_KEY = "aDxmiWrpuZ6E3jonutwOZpfcBKMJYhuce5nq47PjwjxXECOhgA5Zg7GL"


# Hugging Face API (for AI-generated images)
HUGGINGFACE_API_TOKEN = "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"  # Starts with hf_

# Pixabay API (Optional - for more real images)
PIXABAY_API_KEY = "YOUR_PIXABAY_KEY_HERE"  # Optional

def check_api_keys():
    """Check if API keys are configured"""
    
    keys = {
        'Unsplash': UNSPLASH_ACCESS_KEY,
        'Pexels': PEXELS_API_KEY,
        'Hugging Face': HUGGINGFACE_API_TOKEN
    }
    
    optional_keys = {
        'Pixabay (Optional)': PIXABAY_API_KEY
    }
    
    all_set = True
    print("\n🔑 Required API Keys Status:")
    print("="*60)
    
    for name, key in keys.items():
        if key and "YOUR_" not in key and len(key) > 10:
            print(f"✅ {name}: Configured")
        else:
            print(f"❌ {name}: NOT SET")
            all_set = False
    
    print("\n🔑 Optional API Keys:")
    print("="*60)
    
    for name, key in optional_keys.items():
        if key and "YOUR_" not in key and len(key) > 10:
            print(f"✅ {name}: Configured")
        else:
            print(f"⚪ {name}: Not set (optional)")
    
    print("="*60)
    
    if not all_set:
        print("\n⚠️  Please add your API keys to api_keys.py")
        print("\nHow to get keys:")
        print("1. Unsplash: https://unsplash.com/developers")
        print("2. Pexels: https://www.pexels.com/api/")
        print("3. Hugging Face: https://huggingface.co/settings/tokens")
        print("4. Pixabay (optional): https://pixabay.com/api/docs/")
        return False
    
    print("\n✅ All required API keys configured!")
    return True

if __name__ == "__main__":
    check_api_keys()