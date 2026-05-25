import argparse
import sys
from config import Config
from pipeline import run_pipeline

def main():
    parser=argparse.ArgumentParser(description="ECG image->clinical report")
    parser.add_argument("--image", required=True, help="Path to the ECG image")
    args=parser.parse_args()
    try:
        result=run_pipeline(args.image, Config)
    except Exception as exc:
        print(f"\nPipeline failed: {exc}",file=sys.stderr)
        sys.exit(1)
    print("FINAL ECG REPORT")
    print(result["report_markdown"])

if __name__ == "__main__":
    main()