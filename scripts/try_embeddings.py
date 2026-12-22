"""See how the real embedding model scores pairs of questions.

Run from the project folder:  python scripts/try_embeddings.py
The first run downloads the model (about 90 MB).
"""

import numpy as np

from app.embeddings import SentenceTransformerEmbedder

PAIRS = [
    ("How do I reset my password?", "I forgot my password, how can I change it?"),  # same meaning
    ("What are your opening hours?", "When are you open?"),                       # same meaning
    ("How do I reset my password?", "How do I delete my account?"),               # related, different
    ("How do I reset my password?", "Write a poem about the monsoon"),            # unrelated
]

embedder = SentenceTransformerEmbedder()
for a, b in PAIRS:
    similarity = float(np.dot(embedder.embed(a), embedder.embed(b)))  # vectors are normalised
    print(f"{similarity:.3f}  {a!r}  vs  {b!r}")
