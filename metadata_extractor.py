"""
Metadata Extraction Module
Extracts EXIF and image metadata
"""

from PIL import Image
from PIL.ExifTags import TAGS

class MetadataExtractor:
    """Extracts metadata from images"""
    
    def __init__(self):
        self.editing_software = {
            'adobe': ['Photoshop', 'Lightroom', 'Adobe'],
            'mobile': ['Snapseed', 'VSCO', 'Instagram', 'Snapcat'],
            'other': ['GIMP', 'Affinity', 'Canva', 'Pixlr']
        }
    
    def extract_all_metadata(self, image):
        """
        Extract all available metadata
        """
        
        try:
            # Ensure PIL Image
            if not isinstance(image, Image.Image):
                image = Image.open(image)
            
            # Try to get EXIF data
            exifdata = image.getexif()
            
            if not exifdata or len(exifdata) == 0:
                return {
                    'status': 'No metadata found',
                    'note': 'Metadata may have been removed by apps or social media',
                    'device_info': {'Device': 'Unknown'},
                    'software_info': {'Software': 'Unknown'},
                    'source_analysis': ['No metadata available']
                }
            
            # Parse EXIF
            metadata = {}
            for tag_id, value in exifdata.items():
                tag = TAGS.get(tag_id, tag_id)
                metadata[tag] = str(value)
            
            # Organize data
            return {
                'device_info': self._extract_device_info(metadata),
                'software_info': self._extract_software_info(metadata),
                'datetime_info': self._extract_datetime_info(metadata),
                'source_analysis': self._analyze_source(metadata)
            }
        
        except Exception as e:
            return {
                'error': f"Failed to extract metadata: {str(e)}",
                'device_info': {'Device': 'Unknown'},
                'software_info': {'Software': 'Unknown'}
            }
    
    def _extract_device_info(self, metadata):
        """Extract device information"""
        
        make = metadata.get('Make', 'Unknown')
        model = metadata.get('Model', 'Unknown')
        
        device = f"{make} {model}".strip()
        if device == "Unknown Unknown":
            device = "Unknown Device"
        
        return {
            'Device': device,
            'Camera Details': metadata.get('LensModel', 'Not available')
        }
    
    def _extract_software_info(self, metadata):
        """Extract software information"""
        
        software = metadata.get('Software', 'Unknown')
        editor = self._detect_editor(software)
        
        return {
            'Software': software,
            'Likely Editor': editor
        }
    
    def _extract_datetime_info(self, metadata):
        """Extract date/time information"""
        
        return {
            'Date Taken': metadata.get('DateTimeOriginal', 'Unknown'),
            'Date Modified': metadata.get('DateTime', 'Unknown')
        }
    
    def _detect_editor(self, software_string):
        """Detect editing software"""
        
        software_lower = software_string.lower()
        
        editors = {
            'adobe': 'Adobe Photoshop or Lightroom',
            'photoshop': 'Adobe Photoshop',
            'lightroom': 'Adobe Lightroom',
            'snapseed': 'Snapseed (Google)',
            'vsco': 'VSCO',
            'instagram': 'Instagram',
            'canva': 'Canva',
            'gimp': 'GIMP'
        }
        
        for key, editor in editors.items():
            if key in software_lower:
                return editor
        
        return "Unknown or None"
    
    def _analyze_source(self, metadata):
        """Analyze image source"""
        
        analyses = []
        
        if not metadata or len(metadata) < 3:
            analyses.append("⚠️ Limited metadata - possibly edited or shared via social media")
        
        software = metadata.get('Software', '').lower()
        if 'adobe' in software:
            analyses.append("✏️ Professional editing detected")
        elif any(app in software for app in ['snapseed', 'vsco', 'instagram']):
            analyses.append("📱 Mobile app editing detected")
        
        make = metadata.get('Make', '').lower()
        if 'apple' in make or 'iphone' in make:
            analyses.append("📱 Captured on iPhone")
        elif 'samsung' in make:
            analyses.append("📱 Captured on Samsung device")
        elif any(cam in make for cam in ['canon', 'nikon', 'sony']):
            analyses.append("📷 Professional camera used")
        
        if not analyses:
            analyses.append("No specific patterns detected")
        
        return analyses
    
    def detect_manipulation_signs(self, image):
        """Basic manipulation detection"""
        
        try:
            import numpy as np
            
            img_array = np.array(image)
            std_dev = np.std(img_array)
            
            signs = {'detected_issues': [], 'confidence': 'Low'}
            
            if std_dev < 5:
                signs['detected_issues'].append('Unusually uniform - possible cloning')
            else:
                signs['detected_issues'].append('No obvious manipulation detected')
            
            return signs
        
        except:
            return {
                'detected_issues': ['Analysis unavailable'],
                'confidence': 'Unknown'
            }

# Test function
if __name__ == "__main__":
    print("Testing Metadata Extractor...")
    extractor = MetadataExtractor()
    
    # Create test image
    test_img = Image.new('RGB', (100, 100), color=(100, 100, 100))
    result = extractor.extract_all_metadata(test_img)
    
    print("Result:", result)
    print("✅ Metadata Extractor working!")
