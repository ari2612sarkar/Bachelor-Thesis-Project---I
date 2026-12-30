import os
import yaml
import requests
import pandas as pd
import logging
from PIL import Image
from io import BytesIO
import imagehash
from datetime import datetime
from tqdm import tqdm
import time
import uuid
import sys
from bs4 import BeautifulSoup
# Configure logging
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/dataset_collection.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("MughalDataset")

class MughalDatasetCollector:
    def __init__(self, config_path="config_mughal.yaml"):
        # Load configuration
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.metadata_path = os.path.join(
            self.config['directories']['metadata'], 
            self.config['metadata']['output_file']
        )
        
        self.min_res = self.config['filters']['min_resolution_px']
        
        # Load existing metadata to resume or prevent duplicates
        if os.path.exists(self.metadata_path):
            self.metadata_df = pd.read_csv(self.metadata_path)
            # Create a set of existing hashes for quick duplicate checking
            if 'image_hash' in self.metadata_df.columns:
                self.existing_hashes = set(self.metadata_df['image_hash'].dropna())
            else:
                self.existing_hashes = set()
                self.metadata_df['image_hash'] = None
        else:
            self.metadata_df = pd.DataFrame(columns=[
                "image_id", "filename", "style", "substyle", "artist", "artist_known", 
                "title", "year", "estimated_year", "century", "historical_period", 
                "region", "state", "country", "museum", "collection", "source_url", 
                "image_url", "license", "resolution", "file_size", "download_date", 
                "authenticity", "source_type", "notes", "image_hash"
            ])
            self.existing_hashes = set()
            
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "MughalArtResearchCollector/1.0 (Academic Research; contact: researcher@example.edu)"
        })

    def is_duplicate(self, img_hash):
        """Check if an image hash already exists (exact match)"""
        return str(img_hash) in self.existing_hashes
    
    def process_image(self, img_content, output_path):
        """Validates, hashes, and saves the image."""
        try:
            img = Image.open(BytesIO(img_content))
            
            # Check for CMYK or other modes that might need conversion
            if img.mode != 'RGB':
                img = img.convert('RGB')
                
            width, height = img.size
            
            # 1. Filter: Resolution Check
            if width < self.min_res or height < self.min_res:
                logger.debug(f"Image rejected: Resolution too low ({width}x{height})")
                return False, None, f"{width}x{height}", 0
                
            # 2. Filter: Duplicate Check (pHash)
            img_hash = imagehash.phash(img)
            if self.is_duplicate(img_hash):
                logger.debug(f"Image rejected: Duplicate detected (Hash: {img_hash})")
                return False, None, f"{width}x{height}", len(img_content)
                
            # Save Image
            img.save(output_path, "JPEG", quality=95)
            self.existing_hashes.add(str(img_hash))
            
            return True, str(img_hash), f"{width}x{height}", len(img_content)
            
        except Exception as e:
            logger.error(f"Error processing image: {e}")
            return False, None, None, 0

    def save_metadata(self, row_dict):
        """Append a new row to the metadata dataframe and save."""
        # Clean dictionary keys to match dataframe columns
        valid_keys = set(self.metadata_df.columns)
        filtered_row = {k: v for k, v in row_dict.items() if k in valid_keys}
        
        # Append to dataframe
        new_df = pd.DataFrame([filtered_row])
        self.metadata_df = pd.concat([self.metadata_df, new_df], ignore_index=True)
        
        # Save to CSV
        self.metadata_df.to_csv(self.metadata_path, index=False)

    def fetch_from_met_museum(self):
        """Collector specifically for Metropolitan Museum of Art API"""
        met_config = self.config['sources']['met_museum']
        if not met_config['enabled']:
            return
            
        logger.info("Starting collection from Metropolitan Museum of Art")
        base_api = met_config['api_url']
        
        for query in met_config['search_queries']:
            logger.info(f"Querying Met Museum for: {query}")
            search_url = f"{base_api}/search?q={query}&hasImages=true&medium=Paintings|Watercolors"
            
            try:
                response = self.session.get(search_url)
                response.raise_for_status()
                data = response.json()
                
                object_ids = data.get('objectIDs', [])
                if not object_ids:
                    continue
                    
                limit = met_config['limit_per_query']
                object_ids = object_ids[:limit]
                
                for obj_id in tqdm(object_ids, desc=f"Met Museum ({query})"):
                    # Check if already processed this source URL
                    source_url = f"https://www.metmuseum.org/art/collection/search/{obj_id}"
                    if source_url in self.metadata_df['source_url'].values:
                        continue
                        
                    time.sleep(0.5) # Be respectful to the API
                    
                    obj_url = f"{base_api}/objects/{obj_id}"
                    obj_res = self.session.get(obj_url)
                    if obj_res.status_code != 200:
                        continue
                        
                    obj_data = obj_res.json()
                    
                    # Only look at public domain / primary images
                    img_url = obj_data.get('primaryImage')
                    if not img_url:
                        continue
                        
                    # Filter for relevance if needed (e.g. check department)
                    if "Islamic" not in obj_data.get('department', '') and "Asian" not in obj_data.get('department', ''):
                        continue
                        
                    # Download image
                    img_res = self.session.get(img_url)
                    if img_res.status_code != 200:
                        continue
                        
                    # Generate IDs and Paths
                    image_id = f"mughal_{uuid.uuid4().hex[:8]}"
                    filename = f"{image_id}.jpg"
                    
                    is_historical = True # Met is generally historical
                    sub_dir = "historical" if is_historical else "modern"
                    output_path = os.path.join(self.config['directories']['base'], sub_dir, filename)
                    
                    # Process image (validates res and duplicates)
                    success, img_hash, resolution, file_size = self.process_image(img_res.content, output_path)
                    
                    if success:
                        # Extract metadata
                        artist = obj_data.get('artistDisplayName', 'Unknown')
                        row = {
                            "image_id": image_id,
                            "filename": filename,
                            "style": "Mughal",
                            "substyle": obj_data.get('classification', ''),
                            "artist": artist,
                            "artist_known": artist != 'Unknown' and artist != '',
                            "title": obj_data.get('title', 'Unknown'),
                            "year": obj_data.get('objectDate', ''),
                            "century": "", # Can be parsed from year
                            "historical_period": "Mughal Empire",
                            "region": obj_data.get('culture', 'India'),
                            "museum": "Metropolitan Museum of Art",
                            "source_url": source_url,
                            "image_url": img_url,
                            "license": "Public Domain (CC0)" if obj_data.get('isPublicDomain') else "Restricted",
                            "resolution": resolution,
                            "file_size": file_size,
                            "download_date": datetime.now().strftime("%Y-%m-%d"),
                            "authenticity": met_config['reliability_score'],
                            "source_type": "Official Museum API",
                            "image_hash": img_hash
                        }
                        self.save_metadata(row)
                        
            except Exception as e:
                logger.error(f"Error querying Met Museum for {query}: {e}")

    def fetch_from_wikimedia_commons(self):
        """Collector specifically for Wikimedia Commons API"""
        wiki_config = self.config['sources']['wikimedia_commons']
        if not wiki_config['enabled']:
            return
            
        logger.info("Starting collection from Wikimedia Commons")
        base_api = "https://commons.wikimedia.org/w/api.php"
        
        for query in wiki_config['search_queries']:
            logger.info(f"Querying Wikimedia for: {query}")
            
            if query.startswith("Category:"):
                params = {
                    "action": "query",
                    "generator": "categorymembers",
                    "gcmtitle": query,
                    "gcmtype": "file",
                    "gcmlimit": wiki_config['limit_per_query'],
                    "prop": "imageinfo",
                    "iiprop": "url|extmetadata|size",
                    "format": "json"
                }
            else:
                params = {
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": query,
                    "gsrnamespace": 6, # File namespace
                    "gsrlimit": wiki_config['limit_per_query'],
                    "prop": "imageinfo",
                    "iiprop": "url|extmetadata|size",
                    "format": "json"
                }
            
            try:
                response = self.session.get(base_api, params=params)
                response.raise_for_status()
                data = response.json()
                
                pages = data.get('query', {}).get('pages', {})
                if not pages:
                    continue
                    
                for page_id, page_info in tqdm(pages.items(), desc=f"Wikimedia ({query})"):
                    image_info = page_info.get('imageinfo', [{}])[0]
                    img_url = image_info.get('url')
                    if not img_url:
                        continue
                        
                    # Skip non-images
                    if not img_url.lower().endswith(tuple(self.config['filters']['allowed_extensions'])):
                        continue
                        
                    source_url = image_info.get('descriptionurl', '')
                    if source_url in self.metadata_df['source_url'].values:
                        continue
                        
                    ext_meta = image_info.get('extmetadata', {})
                    artist = ext_meta.get('Artist', {}).get('value', 'Unknown')
                    
                    # Clean up HTML from artist if present
                    if "<" in artist:
                        artist = BeautifulSoup(artist, "html.parser").get_text()
                    
                    time.sleep(0.2) # rate limit
                    img_res = self.session.get(img_url)
                    if img_res.status_code != 200:
                        continue
                        
                    image_id = f"mughal_{uuid.uuid4().hex[:8]}"
                    filename = f"{image_id}.jpg"
                    
                    output_path = os.path.join(self.config['directories']['base'], "historical", filename)
                    
                    success, img_hash, resolution, file_size = self.process_image(img_res.content, output_path)
                    
                    if success:
                        museum = ext_meta.get('Institution', {}).get('value', 'Wikimedia Commons')
                        if "<" in museum:
                            museum = BeautifulSoup(museum, "html.parser").get_text()
                            
                        row = {
                            "image_id": image_id,
                            "filename": filename,
                            "style": "Mughal",
                            "artist": artist[:100] if isinstance(artist, str) else 'Unknown',
                            "artist_known": artist != 'Unknown' and artist != '',
                            "title": ext_meta.get('ObjectName', {}).get('value', page_info.get('title', 'Unknown'))[:100],
                            "year": ext_meta.get('DateTimeOriginal', {}).get('value', ''),
                            "historical_period": "Mughal Empire",
                            "museum": museum[:100] if isinstance(museum, str) else 'Wikimedia Commons',
                            "source_url": source_url,
                            "image_url": img_url,
                            "license": ext_meta.get('LicenseShortName', {}).get('value', 'Public Domain'),
                            "resolution": resolution,
                            "file_size": file_size,
                            "download_date": datetime.now().strftime("%Y-%m-%d"),
                            "authenticity": wiki_config['reliability_score'],
                            "source_type": "Wikimedia Commons",
                            "image_hash": img_hash
                        }
                        self.save_metadata(row)
            except Exception as e:
                logger.error(f"Error querying Wikimedia for {category}: {e}")

    def generate_report(self):
        """Generates dataset_summary_mughal.md based on current metadata"""
        if self.metadata_df.empty:
            logger.warning("No data to generate report for.")
            return
            
        report_path = os.path.join(self.config['directories']['reports'], "dataset_summary_mughal.md")
        
        total_images = len(self.metadata_df)
        museum_counts = self.metadata_df['museum'].value_counts().to_dict()
        auth_counts = self.metadata_df['authenticity'].value_counts().to_dict()
        
        # Calculate average resolution (approximation)
        resolutions = self.metadata_df['resolution'].dropna().str.split('x')
        if len(resolutions) > 0:
            avg_w = sum(int(r[0]) for r in resolutions) / len(resolutions)
            avg_h = sum(int(r[1]) for r in resolutions) / len(resolutions)
            avg_res = f"{int(avg_w)}x{int(avg_h)}"
        else:
            avg_res = "Unknown"
            
        report_content = f"""# Mughal Art Dataset Summary
*Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*

## Dataset Overview
- **Total Images**: {total_images}
- **Average Resolution**: {avg_res}

## Distribution by Museum
"""
        for museum, count in museum_counts.items():
            report_content += f"- **{museum}**: {count} images\n"
            
        report_content += "\n## Authenticity Scores\n"
        for auth, count in auth_counts.items():
            report_content += f"- **{auth}**: {count} images\n"
            
        report_content += "\n## Data Quality\n"
        known_artists = self.metadata_df['artist_known'].sum()
        report_content += f"- **Known Artists**: {known_artists} ({known_artists/total_images*100:.1f}%)\n"
        
        with open(report_path, "w") as f:
            f.write(report_content)
            
        logger.info(f"Report generated at {report_path}")

    def run(self):
        """Run all enabled collectors"""
        logger.info("Starting Mughal Dataset Collection")
        
        # Ensure directories exist
        for k, v in self.config['directories'].items():
            os.makedirs(v, exist_ok=True)
            
        # Run collectors
        self.fetch_from_met_museum()
        self.fetch_from_wikimedia_commons()
        # Add other collectors here as implemented
        
        # Generate summary
        self.generate_report()
        logger.info("Collection complete.")

if __name__ == "__main__":
    collector = MughalDatasetCollector()
    collector.run()
