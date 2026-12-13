"""Train every FraudSense model and write the artifacts the dashboard reads.

    python train.py
"""
from fraudsense import pipeline

if __name__ == "__main__":
    pipeline.run()
