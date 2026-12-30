# Indian Folk Art Dataset Collector

This framework provides a production-ready, modular architecture to securely and effectively scrape, filter, and organize high-quality Indian Folk Art images (specifically for Mughal art).

## Project Structure
```text
Mughal/
├── config_mughal.yaml          # Configuration for sources and filters
├── download_dataset_mughal.py  # Main execution script
├── requirements.txt            # Python dependencies
├── metadata/                   # Contains the main dataset CSV
├── logs/                       # Application logs
├── reports/                    # Auto-generated markdown reports
└── dataset/
    └── mughal/
        ├── historical/         # Historical authentic images
        └── modern/             # Modern reproductions or styles
```

## Setup Instructions

1. Ensure you have Python 3.12 installed.
2. Navigate to the `Mughal` directory.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the collector:
   ```bash
   python download_dataset_mughal.py
   ```

## Key Features

- **Automated Filtering**: Rejects images below `512px` and automatically standardizes the format.
- **Duplicate Detection**: Uses `ImageHash` (pHash) to ensure no duplicate images are saved to the dataset, even if they have different filenames or slight compressions.
- **Resilient Metadata Tracking**: Updates a Pandas DataFrame/CSV on the fly. Interrupted scripts can be resumed without re-downloading existing images.
- **Modular Sources**: The Met Museum API collector is included. You can easily extend `MughalDatasetCollector` with new methods (like `fetch_from_wikimedia`) and hook them up in the `run()` function.

## Adding New Sources

Due to strong anti-scraping measures on websites like *Google Arts & Culture* and *National Museum India*, we rely on Open APIs or carefully constructed scrapers. 

To add a new source:
1. Add configuration to `config_mughal.yaml` under `sources`.
2. Create a new method in `MughalDatasetCollector` (e.g., `def fetch_from_ngma(self):`).
3. Ensure it calls `self.process_image()` to enforce quality standards and duplicate checking.
4. Save extracted data via `self.save_metadata()`.
