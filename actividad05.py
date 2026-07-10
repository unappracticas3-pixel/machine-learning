import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import fetch_20newsgroups, fetch_olivetti_faces
from sklearn.decomposition import NMF, PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

RANDOM_STATE = 42


def caso_clustering_jerarquico():
    print("[1] Clustering jerárquico con 20 Newsgroups")
    newsgroups = fetch_20newsgroups(
        subset="all",
        remove=("headers", "footers", "quotes"),
        random_state=RANDOM_STATE,
    )

    vectorizer = TfidfVectorizer(max_df=0.95, min_df=2, stop_words="english")
    X_tfidf = vectorizer.fit_transform(newsgroups.data)

    svd = TruncatedSVD(n_components=100, random_state=RANDOM_STATE)
    X_reduced = svd.fit_transform(X_tfidf)

    results = []
    for linkage in ["ward", "average", "complete"]:
        if linkage == "ward":
            model = AgglomerativeClustering(n_clusters=20, linkage=linkage)
        else:
            model = AgglomerativeClustering(n_clusters=20, linkage=linkage, metric="euclidean")

        labels = model.fit_predict(X_reduced)
        silhouette = silhouette_score(X_reduced, labels)
        ari = adjusted_rand_score(newsgroups.target, labels)
        results.append((linkage, silhouette, ari))
        print(f"- linkage={linkage:>8} | silhouette={silhouette:.4f} | ARI={ari:.4f}")

    best_linkage, best_silhouette, best_ari = max(results, key=lambda x: x[1])
    print(f"- Mejor criterio: {best_linkage} (silhouette={best_silhouette:.4f}, ARI={best_ari:.4f})")

    best_model = AgglomerativeClustering(n_clusters=20, linkage=best_linkage)
    if best_linkage == "ward":
        best_labels = best_model.fit_predict(X_reduced)
    else:
        best_labels = best_model.fit_predict(X_reduced)

    terms = np.array(vectorizer.get_feature_names_out())
    for cluster_id in range(5):
        members = np.where(best_labels == cluster_id)[0]
        if len(members) == 0:
            continue
        center = X_tfidf[members].mean(axis=0).A1
        top_idx = np.argsort(center)[::-1][:10]
        top_terms = terms[top_idx]
        print(f"- Cluster {cluster_id}: {', '.join(top_terms)}")

    print("- Hallazgos: los grupos formados capturan temáticas similares de noticias y el criterio con mejor separación es el seleccionado.")



def caso_pca_eigenfaces():
    print("\n[2] Reconocimiento de rostros con PCA (Eigenfaces)")
    faces = fetch_olivetti_faces(shuffle=True, random_state=RANDOM_STATE)
    X = faces.data
    y = faces.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    pca = PCA(n_components=100, whiten=True, random_state=RANDOM_STATE)
    knn = KNeighborsClassifier(n_neighbors=1)
    model = make_pipeline(pca, knn)
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)
    print(f"- Precisión en reconocimiento: {accuracy:.4f}")

    sample = X_test[0].reshape(64, 64)
    transformed = pca.transform([X_test[0]])
    reconstructed = pca.inverse_transform(transformed).reshape(64, 64)

    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    axes[0].imshow(sample, cmap="gray")
    axes[0].set_title("Original")
    axes[0].axis("off")
    axes[1].imshow(reconstructed, cmap="gray")
    axes[1].set_title("Reconstrucción PCA")
    axes[1].axis("off")
    plt.tight_layout()
    plt.savefig("eigenfaces_sample.png", dpi=150)
    plt.close(fig)
    print("- Imagen guardada en: eigenfaces_sample.png")



def caso_nmf_recomendacion():
    print("\n[3] Recomendación de artículos con NMF y similitud de coseno")
    newsgroups = fetch_20newsgroups(
        subset="all",
        remove=("headers", "footers", "quotes"),
        random_state=RANDOM_STATE,
    )

    vectorizer = TfidfVectorizer(max_df=0.95, min_df=2, stop_words="english")
    X_tfidf = vectorizer.fit_transform(newsgroups.data)

    nmf = NMF(n_components=50, random_state=RANDOM_STATE, init="nndsvda")
    W = nmf.fit_transform(X_tfidf)
    similarity = cosine_similarity(W)

    idx = 0
    scores = similarity[idx]
    neighbors = np.argsort(scores)[::-1][1:6]

    print(f"- Artículo actual: {newsgroups.data[idx][:120]}...")
    print(f"- Categoría: {newsgroups.target_names[newsgroups.target[idx]]}")
    print("- Artículos recomendados:")
    for j, neighbor in enumerate(neighbors, 1):
        print(f"{j}. {newsgroups.data[neighbor][:120]}...")
        print(f"   Categoría: {newsgroups.target_names[newsgroups.target[neighbor]]}")


if __name__ == "__main__":
    caso_clustering_jerarquico()
    caso_pca_eigenfaces()
    caso_nmf_recomendacion()
