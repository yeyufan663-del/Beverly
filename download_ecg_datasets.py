#!/usr/bin/env python3
"""
Comprehensive ECG Dataset Download Script
Downloads all major ECG datasets for biometric identification and neural network research
Supports: ECG-ID, MIT-BIH, CYBHi, PTB, PTB-XL, INCART, Fantasia, UofTDB, and more

Usage:
    python download_ecg_datasets.py --all
    python download_ecg_datasets.py --dataset MIT-BIH ECG-ID PTB
    python download_ecg_datasets.py --dataset all --output_dir ./ecg_data
"""

import os
import sys
import argparse
import subprocess
import json
from pathlib import Path
from typing import List, Dict, Optional
import urllib.request
import urllib.error
from datetime import datetime

# ANSI color codes for output
class Colors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

# Dataset configurations
DATASETS = {
    "MIT-BIH": {
        "name": "MIT-BIH Arrhythmia Database",
        "url": "https://physionet.org/static/published-projects/mitdb/mit-bih-arrhythmia-database-1.0.0.zip",
        "description": "Classic database for ECG arrhythmia detection (47 subjects, 48 records)",
        "method": "physionet",
        "requires_auth": True,
        "size": "~15 MB"
    },
    "ECG-ID": {
        "name": "ECG-ID Database",
        "url": "https://physionet.org/static/published-projects/ecgiddb/ecg-id-electrocardiogram-database-for-identification-1.0.0.zip",
        "description": "Designed for biometric identification (90 subjects, 310 records)",
        "method": "physionet",
        "requires_auth": True,
        "size": "~15 MB"
    },
    "CYBHi": {
        "name": "CYBHi ECG Biometric Dataset",
        "url": "https://github.com/BHI-biometrics/CYBHi_DB",
        "description": "Multi-session ECG for biometrics (126 subjects)",
        "method": "github",
        "requires_auth": False,
        "size": "~50 MB"
    },
    "PTB": {
        "name": "PTB Diagnostic ECG Database",
        "url": "https://physionet.org/static/published-projects/ptbdb/ptb-diagnostic-ecg-database-1.0.0.zip",
        "description": "Clinical ECG data (290 subjects, 549 records, 12-lead)",
        "method": "physionet",
        "requires_auth": True,
        "size": "~400 MB"
    },
    "PTB-XL": {
        "name": "PTB-XL ECG Database",
        "url": "https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip",
        "description": "Large-scale clinical ECG (18,885 subjects, 21,000+ records, 12-lead)",
        "method": "physionet",
        "requires_auth": True,
        "size": "~1.5 GB"
    },
    "INCART": {
        "name": "INCART Database",
        "url": "https://physionet.org/static/published-projects/incartdb/incart-arrhythmia-database-1.0.0.zip",
        "description": "Russian arrhythmia database (75 subjects, 12-lead)",
        "method": "physionet",
        "requires_auth": True,
        "size": "~50 MB"
    },
    "Fantasia": {
        "name": "Fantasia Database",
        "url": "https://physionet.org/static/published-projects/fantasia/fantasia-database-electrocardiograms-and-respiration-1.0.0.zip",
        "description": "Long-term ECG recordings (40 subjects, 2 hours each)",
        "method": "physionet",
        "requires_auth": True,
        "size": "~200 MB"
    },
    "NSR-DB": {
        "name": "MIT-BIH Normal Sinus Rhythm Database",
        "url": "https://physionet.org/static/published-projects/nsrdb/mit-bih-normal-sinus-rhythm-database-1.0.0.zip",
        "description": "Normal heart rhythm baseline (18 subjects, long-term)",
        "method": "physionet",
        "requires_auth": True,
        "size": "~60 MB"
    },
    "European-ST": {
        "name": "European ST-T Database",
        "url": "https://physionet.org/static/published-projects/edb/european-st-t-database-1.0.0.zip",
        "description": "ST-segment and T-wave analysis (90 subjects)",
        "method": "physionet",
        "requires_auth": True,
        "size": "~30 MB"
    },
    "QT-DB": {
        "name": "QT Database",
        "url": "https://physionet.org/static/published-projects/qtdb/qt-database-1.0.0.zip",
        "description": "QRS complex and QT interval (105 subjects)",
        "method": "physionet",
        "requires_auth": True,
        "size": "~20 MB"
    },
    "Shaoxing": {
        "name": "Chapman University Shaoxing Dataset",
        "url": "https://physionet.org/static/published-projects/shaoxing/chapman-university-12-lead-ecg-dataset-with-abnormality-labels-shaoxing-1.0.0.zip",
        "description": "Large single-lead ECG (10,000+ records)",
        "method": "physionet",
        "requires_auth": True,
        "size": "~500 MB"
    },
    "CPSC-2018": {
        "name": "CPSC 2018 Challenge Dataset",
        "url": "https://physionet.org/static/published-projects/challenge-2018/china-physiological-signal-challenge-database-2018-version-1-1.0.0.zip",
        "description": "Multi-class arrhythmia dataset (12-lead)",
        "method": "physionet",
        "requires_auth": True,
        "size": "~200 MB"
    }
}

class ECGDatasetDownloader:
    def __init__(self, output_dir: str = "./ecg_datasets", skip_existing: bool = True):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.skip_existing = skip_existing
        self.log_file = self.output_dir / "download_log.txt"
        self.summary_file = self.output_dir / "datasets_summary.json"
        self.failed_datasets = []
        self.successful_datasets = []
        
    def print_header(self):
        """Print script header"""
        print(f"\n{Colors.HEADER}{Colors.BOLD}")
        print("=" * 80)
        print("ECG BIOMETRIC DATASET DOWNLOADER")
        print("For identification and neural network research")
        print("=" * 80)
        print(f"{Colors.ENDC}\n")
    
    def log_message(self, message: str):
        """Log message to both console and file"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_msg = f"[{timestamp}] {message}"
        print(log_msg)
        with open(self.log_file, 'a') as f:
            f.write(log_msg + "\n")
    
    def print_dataset_info(self):
        """Print available datasets"""
        print(f"{Colors.OKBLUE}{Colors.BOLD}Available Datasets:{Colors.ENDC}\n")
        for idx, (key, info) in enumerate(DATASETS.items(), 1):
            print(f"{idx:2d}. {Colors.BOLD}{key:<20}{Colors.ENDC} - {info['name']}")
            print(f"    Description: {info['description']}")
            print(f"    Size: {info['size']}")
            print()
    
    def download_with_wget(self, url: str, output_path: Path) -> bool:
        """Download file using wget"""
        try:
            cmd = f"wget -c -O {output_path} {url}"
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            return result.returncode == 0
        except Exception as e:
            self.log_message(f"{Colors.FAIL}Error downloading with wget: {e}{Colors.ENDC}")
            return False
    
    def download_with_curl(self, url: str, output_path: Path) -> bool:
        """Download file using curl"""
        try:
            cmd = f"curl -L -o {output_path} {url}"
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            return result.returncode == 0
        except Exception as e:
            self.log_message(f"{Colors.FAIL}Error downloading with curl: {e}{Colors.ENDC}")
            return False
    
    def download_with_urllib(self, url: str, output_path: Path) -> bool:
        """Download file using urllib (Python built-in)"""
        try:
            self.log_message(f"Downloading from: {url}")
            urllib.request.urlretrieve(url, output_path)
            return True
        except Exception as e:
            self.log_message(f"{Colors.FAIL}Error downloading with urllib: {e}{Colors.ENDC}")
            return False
    
    def extract_zip(self, zip_path: Path, extract_dir: Path) -> bool:
        """Extract zip file"""
        try:
            import zipfile
            self.log_message(f"Extracting {zip_path.name}...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(extract_dir)
            self.log_message(f"{Colors.OKGREEN}Extraction successful{Colors.ENDC}")
            return True
        except Exception as e:
            self.log_message(f"{Colors.FAIL}Error extracting {zip_path.name}: {e}{Colors.ENDC}")
            return False
    
    def clone_github_repo(self, url: str, output_path: Path) -> bool:
        """Clone GitHub repository"""
        try:
            self.log_message(f"Cloning repository from: {url}")
            cmd = f"git clone {url} {output_path}"
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            if result.returncode == 0:
                self.log_message(f"{Colors.OKGREEN}Repository cloned successfully{Colors.ENDC}")
                return True
            else:
                self.log_message(f"{Colors.FAIL}Error cloning repository: {result.stderr}{Colors.ENDC}")
                return False
        except Exception as e:
            self.log_message(f"{Colors.FAIL}Error cloning repository: {e}{Colors.ENDC}")
            return False
    
    def download_physionet_with_auth(self, dataset_key: str) -> bool:
        """Download from PhysioNet with authentication"""
        print(f"\n{Colors.WARNING}Note: PhysioNet datasets require free registration{Colors.ENDC}")
        print(f"Visit: https://physionet.org/register/ to create an account\n")
        
        username = input(f"{Colors.OKCYAN}Enter PhysioNet username: {Colors.ENDC}")
        password = input(f"{Colors.OKCYAN}Enter PhysioNet password: {Colors.ENDC}")
        
        dataset_info = DATASETS[dataset_key]
        dataset_dir = self.output_dir / dataset_key
        dataset_dir.mkdir(parents=True, exist_ok=True)
        
        zip_path = dataset_dir / f"{dataset_key}.zip"
        
        try:
            # Use wget with basic auth
            cmd = f"wget -c -O {zip_path} --user={username} --password={password} {dataset_info['url']}"
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            
            if result.returncode == 0:
                self.log_message(f"{Colors.OKGREEN}Downloaded: {dataset_key}{Colors.ENDC}")
                self.extract_zip(zip_path, dataset_dir)
                return True
            else:
                self.log_message(f"{Colors.FAIL}Failed to download {dataset_key}: {result.stderr}{Colors.ENDC}")
                return False
        except Exception as e:
            self.log_message(f"{Colors.FAIL}Error: {e}{Colors.ENDC}")
            return False
    
    def download_dataset(self, dataset_key: str) -> bool:
        """Download a single dataset"""
        if dataset_key not in DATASETS:
            self.log_message(f"{Colors.FAIL}Unknown dataset: {dataset_key}{Colors.ENDC}")
            return False
        
        dataset_info = DATASETS[dataset_key]
        dataset_dir = self.output_dir / dataset_key
        
        # Check if already exists
        if self.skip_existing and dataset_dir.exists() and list(dataset_dir.glob("*")):
            self.log_message(f"{Colors.OKGREEN}[SKIPPED] {dataset_key} already exists{Colors.ENDC}")
            self.successful_datasets.append(dataset_key)
            return True
        
        dataset_dir.mkdir(parents=True, exist_ok=True)
        
        self.log_message(f"\n{Colors.BOLD}{Colors.OKCYAN}Downloading: {dataset_key}{Colors.ENDC}")
        self.log_message(f"Description: {dataset_info['description']}")
        self.log_message(f"Size: {dataset_info['size']}")
        
        try:
            if dataset_info['method'] == 'github':
                # Clone GitHub repository
                success = self.clone_github_repo(dataset_info['url'], dataset_dir)
            
            elif dataset_info['method'] == 'physionet':
                if dataset_info['requires_auth']:
                    # Requires authentication
                    success = self.download_physionet_with_auth(dataset_key)
                else:
                    # Try direct download
                    zip_path = dataset_dir / f"{dataset_key}.zip"
                    success = self.download_with_wget(dataset_info['url'], zip_path)
                    
                    if not success:
                        success = self.download_with_curl(dataset_info['url'], zip_path)
                    
                    if not success:
                        success = self.download_with_urllib(dataset_info['url'], zip_path)
                    
                    if success and zip_path.exists():
                        self.extract_zip(zip_path, dataset_dir)
            else:
                success = False
            
            if success:
                self.log_message(f"{Colors.OKGREEN}✓ Successfully downloaded: {dataset_key}{Colors.ENDC}")
                self.successful_datasets.append(dataset_key)
            else:
                self.log_message(f"{Colors.FAIL}✗ Failed to download: {dataset_key}{Colors.ENDC}")
                self.failed_datasets.append(dataset_key)
            
            return success
        
        except Exception as e:
            self.log_message(f"{Colors.FAIL}✗ Error downloading {dataset_key}: {e}{Colors.ENDC}")
            self.failed_datasets.append(dataset_key)
            return False
    
    def download_multiple(self, dataset_keys: List[str]):
        """Download multiple datasets"""
        self.print_header()
        
        # Validate dataset keys
        valid_keys = [k for k in dataset_keys if k in DATASETS]
        invalid_keys = [k for k in dataset_keys if k not in DATASETS]
        
        if invalid_keys:
            self.log_message(f"{Colors.WARNING}Unknown datasets: {', '.join(invalid_keys)}{Colors.ENDC}")
        
        if not valid_keys:
            self.log_message(f"{Colors.FAIL}No valid datasets to download{Colors.ENDC}")
            return
        
        self.log_message(f"Starting downloads to: {self.output_dir}")
        self.log_message(f"Total datasets to download: {len(valid_keys)}")
        
        for idx, dataset_key in enumerate(valid_keys, 1):
            print(f"\n{Colors.BOLD}[{idx}/{len(valid_keys)}]{Colors.ENDC}")
            self.download_dataset(dataset_key)
        
        # Print summary
        self.print_summary()
    
    def print_summary(self):
        """Print download summary"""
        print(f"\n{Colors.BOLD}{Colors.HEADER}")
        print("=" * 80)
        print("DOWNLOAD SUMMARY")
        print("=" * 80)
        print(f"{Colors.ENDC}")
        
        print(f"\n{Colors.OKGREEN}✓ Successful Downloads ({len(self.successful_datasets)}):
{Colors.ENDC}")
        for dataset in self.successful_datasets:
            print(f"  • {dataset}")
        
        if self.failed_datasets:
            print(f"\n{Colors.FAIL}✗ Failed Downloads ({len(self.failed_datasets)}):
{Colors.ENDC}")
            for dataset in self.failed_datasets:
                print(f"  • {dataset}")
        
        print(f"\n{Colors.OKCYAN}Output Directory: {self.output_dir}{Colors.ENDC}")
        print(f"{Colors.OKCYAN}Log File: {self.log_file}{Colors.ENDC}")
        
        # Save summary to JSON
        summary = {
            "timestamp": datetime.now().isoformat(),
            "successful": self.successful_datasets,
            "failed": self.failed_datasets,
            "output_dir": str(self.output_dir),
            "datasets_info": {k: {"name": v["name"], "size": v["size"]} for k, v in DATASETS.items()}
        }
        
        with open(self.summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"{Colors.OKCYAN}Summary File: {self.summary_file}{Colors.ENDC}\n")

def main():
    parser = argparse.ArgumentParser(
        description="Download ECG biometric datasets for neural network research",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download all datasets
  python download_ecg_datasets.py --all
  
  # Download specific datasets
  python download_ecg_datasets.py --dataset MIT-BIH ECG-ID PTB
  
  # List available datasets
  python download_ecg_datasets.py --list
  
  # Custom output directory
  python download_ecg_datasets.py --dataset all --output_dir ./my_ecg_data
        """
    )
    
    parser.add_argument(
        '--all',
        action='store_true',
        help='Download all available datasets'
    )
    
    parser.add_argument(
        '--dataset',
        nargs='+',
        help='Download specific datasets (space-separated)'
    )
    
    parser.add_argument(
        '--list',
        action='store_true',
        help='List all available datasets'
    )
    
    parser.add_argument(
        '--output_dir',
        default='./ecg_datasets',
        help='Output directory for datasets (default: ./ecg_datasets)'
    )
    
    parser.add_argument(
        '--no-skip',
        action='store_true',
        help='Re-download datasets even if they exist'
    )
    
    args = parser.parse_args()
    
    downloader = ECGDatasetDownloader(
        output_dir=args.output_dir,
        skip_existing=not args.no_skip
    )
    
    if args.list:
        downloader.print_header()
        downloader.print_dataset_info()
        return
    
    if args.all:
        datasets_to_download = list(DATASETS.keys())
    elif args.dataset:
        datasets_to_download = args.dataset
    else:
        parser.print_help()
        return
    
    downloader.download_multiple(datasets_to_download)

if __name__ == "__main__":
    main()
