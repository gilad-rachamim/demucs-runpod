# Chord recognition (Chordino / NNLS-Chroma, GPL) on top of the demucs worker - for hakelim.com "lyrics with chords".
FROM ghcr.io/gilad-rachamim/demucs-runpod:latest
RUN apt-get update && apt-get install -y --no-install-recommends g++ libsndfile1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "numpy<2" "librosa==0.10.2.post1" wheel setuptools \
    && pip install --no-cache-dir --no-build-isolation vamp "chord-extractor==0.1.3"
# madmom: the authors' own repository at a pinned commit (PyPI 0.16.1 does not build on python 3.11); models CC BY-NC-SA
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir "cython" mido \
    && pip install --no-cache-dir --no-build-isolation --no-deps "git+https://github.com/CPJKU/madmom@27f032e8947204902c675e5e341a3faf5dc86dae"
COPY chords.py /chords.py
CMD ["python", "-u", "/chords.py"]
