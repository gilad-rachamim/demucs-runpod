# Chord recognition (Chordino / NNLS-Chroma, GPL) on top of the demucs worker - for hakelim.com "lyrics with chords".
FROM ghcr.io/gilad-rachamim/demucs-runpod:latest
RUN apt-get update && apt-get install -y --no-install-recommends g++ libsndfile1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "numpy<2" "librosa==0.10.2.post1" wheel setuptools \
    && pip install --no-cache-dir --no-build-isolation vamp "chord-extractor==0.1.3"
COPY chords.py /chords.py
CMD ["python", "-u", "/chords.py"]
