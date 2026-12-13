"""Download the ULB credit card fraud dataset into data/creditcard.csv."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fraudsense import data  # noqa: E402

if __name__ == "__main__":
    data.download(force="--force" in sys.argv)
    print("Dataset ready.")
