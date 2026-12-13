"""Fit each feature map on the current historical prefix only."""

import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def projections(prompts, vectors, history, query):
    semantic = normalize(vectors.astype(np.float64))
    pca = PCA(
        n_components=min(32, len(history) - 1, semantic.shape[1]), svd_solver="full"
    )
    pca.fit(semantic[history])

    tfidf = TfidfVectorizer()
    words = tfidf.fit_transform([prompts[i] for i in history])
    svd = TruncatedSVD(
        n_components=min(32, len(history) - 1, words.shape[1]), random_state=0
    )
    svd.fit(words)

    def transform(indices):
        lexical = tfidf.transform([prompts[i] for i in indices])
        return pca.transform(semantic[indices]), svd.transform(lexical)

    return transform(history), transform(query)


def features(prompts, vectors, history, query):
    train, test = projections(prompts, vectors, history, query)
    return np.column_stack(train), np.column_stack(test)
