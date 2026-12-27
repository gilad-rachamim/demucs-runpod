# Chord recognition (Chordino / NNLS-Chroma, GPL) on top of the demucs worker - for hakelim.com "lyrics with chords".
FROM ghcr.io/gilad-rachamim/demucs-runpod:latest
RUN apt-get update && apt-get install -y --no-install-recommends g++ libsndfile1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "numpy<2" "librosa==0.10.2.post1" wheel setuptools \
    && pip install --no-cache-dir --no-build-isolation vamp "chord-extractor==0.1.3"
# madmom (CPJKU, PyPI; models CC BY-NC-SA - non commercial): deep-chroma / CNN chord models, compared against Chordino
RUN pip install --no-cache-dir "numpy==1.23.5" "cython<3" "scipy<1.12" mido \
    && pip download --no-cache-dir --no-build-isolation --no-deps --no-binary :all: "madmom==0.16.1" -d /tmp/mm \
    && tar -xzf /tmp/mm/madmom-0.16.1.tar.gz -C /tmp/mm \
    && (cd /tmp/mm/madmom-0.16.1 && find . -name "*.pyx" | while read f; do rm -f "${f%.pyx}.c"; done) \
    && pip install --no-cache-dir --no-build-isolation --no-deps /tmp/mm/madmom-0.16.1 && rm -rf /tmp/mm \
    && d=$(python -c "import importlib.util as u;print(u.find_spec('madmom').submodule_search_locations[0])") \
    && grep -rl "from collections import MutableSequence" $d | xargs -r sed -i "s/from collections import MutableSequence/from collections.abc import MutableSequence/"
COPY chords.py /chords.py
CMD ["python", "-u", "/chords.py"]
