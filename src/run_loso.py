"""Leave one complete physical subject out; remaining subjects train/validate."""
from experiment import main

if __name__ == "__main__":
    main("loso")
