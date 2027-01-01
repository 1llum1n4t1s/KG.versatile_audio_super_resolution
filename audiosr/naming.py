import os


def output_stem(name):
    stem = os.path.basename(os.fspath(name))
    while stem.lower().endswith(".wav"):
        stem = stem[:-4]
    return stem or "outwav"
