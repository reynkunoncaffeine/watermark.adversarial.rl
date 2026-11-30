"""Download the three NLTK corpora used (Brown, Gutenberg, WordNet) from GitHub into ../nltk_data."""
import os, urllib.request, zipfile
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "nltk_data", "corpora"); os.makedirs(root, exist_ok=True)
for name in ("brown", "gutenberg", "wordnet"):
    z = os.path.join(root, name + ".zip")
    urllib.request.urlretrieve(f"https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/{name}.zip", z)
    zipfile.ZipFile(z).extractall(root); print("ok", name)
