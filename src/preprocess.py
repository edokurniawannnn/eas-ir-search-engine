import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

class TextPreprocessor:
    def __init__(self):
        self.stemmer = StemmerFactory().create_stemmer()
        stopwords = set(StopWordRemoverFactory().get_stop_words())
        # Pertahankan kata negasi medis agar makna larangan kesehatan tidak hilang
        self.stopwords = stopwords - {
            "tidak", "bukan", "jangan", "tanpa", "belum", "kurang", "lebih"
        }

    def clean_for_dense(self, text: str) -> str:
        text = re.sub(r"<[^>]+>|http\S+|www\.\S+", " ", str(text))
        return re.sub(r"\s+", " ", text).strip()

    def preprocess_for_bm25(self, text: str) -> list:
        text = re.sub(r"[^a-z0-9\s]", " ", self.clean_for_dense(text).lower())
        return [
            self.stemmer.stem(t)
            for t in text.split()
            if t not in self.stopwords and len(t) > 1
        ]
