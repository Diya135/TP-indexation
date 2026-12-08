import math
import re
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from rank_bm25 import BM25Okapi


# Liste des mots vides anglais (reprise du TP3)
stopwords = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "in", "into", "is", "it", "its", "of", "on", "or", "that",
    "the", "to", "was", "were", "with", "over"
}


# Charge un fichier TSV (DocID \t Texte) dans un dictionnaire {id: texte}
def charger_tsv(fichier):
    chemin = os.path.join(os.path.dirname(__file__), fichier) if "__file__" in globals() else fichier
    data = {}
    with open(chemin, "r", encoding="utf-8") as f:
        for ligne in f:
            ligne = ligne.strip()
            if ligne:
                parties = ligne.split("\t", 1)
                if len(parties) == 2:
                    data[parties[0].strip()] = parties[1].strip()
    return data


# Charge les jugements de pertinence sous forme {query_id: {doc_id: grade}}
def charger_qrels(fichier="qrels.tsv"):
    chemin = os.path.join(os.path.dirname(__file__), fichier) if "__file__" in globals() else fichier
    qrels = {}
    with open(chemin, "r", encoding="utf-8") as f:
        for ligne in f:
            ligne = ligne.strip()
            if ligne:
                parties = ligne.split()
                if len(parties) >= 3:
                    qid, doc_id, grade = parties[0], parties[1], int(parties[2])
                    if qid not in qrels:
                        qrels[qid] = {}
                    qrels[qid][doc_id] = grade
    return qrels


# Pipeline de pretraitement : minuscules, tokenisation alphanumerique et filtrage stopwords optionnel
def preprocess(text, use_stopwords=True):
    tokens = re.findall(r"\b\w+\b", text.lower())
    if use_stopwords:
        tokens = [t for t in tokens if t not in stopwords]
    return tokens


# Construit l'index inverse enrichi : dict {terme: {"df": int, "postings": {doc_id: {"tf": int}}}}
# Ce choix de structure permet d'acceder en O(1) au df et aux postings d'un terme.
def construire_index_enrichi(documents, use_stopwords=True):
    index_inverse = {}
    for doc_id, texte in documents.items():
        termes = preprocess(texte, use_stopwords=use_stopwords)
        tf_doc = {}
        for t in termes:
            tf_doc[t] = tf_doc.get(t, 0) + 1
        for terme, tf in tf_doc.items():
            if terme not in index_inverse:
                index_inverse[terme] = {"df": 0, "postings": {}}
            index_inverse[terme]["postings"][doc_id] = {"tf": tf}

    for terme in index_inverse:
        index_inverse[terme]["df"] = len(index_inverse[terme]["postings"])
    return index_inverse


# --- Fonctions TF-IDF / Cosinus / Booleen reprises du TP3 ---

def calculer_idf(terme, index_inverse, N):
    if terme in index_inverse and index_inverse[terme]["df"] > 0:
        return math.log10(N / index_inverse[terme]["df"])
    return 0.0


def poids_tfidf(terme, doc_id, index_inverse, N):
    if terme in index_inverse and doc_id in index_inverse[terme]["postings"]:
        tf = index_inverse[terme]["postings"][doc_id]["tf"]
        return (1 + math.log10(tf)) * calculer_idf(terme, index_inverse, N)
    return 0.0


def document_vector(doc_id, vocabulary, index_inverse, N):
    return [poids_tfidf(terme, doc_id, index_inverse, N) for terme in vocabulary]


def query_vector(query, vocabulary, index_inverse, N):
    tokens = preprocess(query)
    tf_q = {}
    for t in tokens:
        tf_q[t] = tf_q.get(t, 0) + 1
    vec = []
    for terme in vocabulary:
        if terme in tf_q:
            vec.append((1 + math.log10(tf_q[terme])) * calculer_idf(terme, index_inverse, N))
        else:
            vec.append(0.0)
    return vec


def cosine_similarity(v1, v2):
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    if n1 == 0 or n2 == 0:
        return 0.0
    return dot / (n1 * n2)


def search_tfidf(query, documents, index_inverse, vocabulary, N, k=5):
    vq = query_vector(query, vocabulary, index_inverse, N)
    scores = []
    for doc_id, texte in documents.items():
        vd = document_vector(doc_id, vocabulary, index_inverse, N)
        sc = cosine_similarity(vq, vd)
        if sc > 0:
            scores.append((doc_id, sc, texte))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:k]


def recherche_booleenne_and(query, index_inverse):
    termes = preprocess(query)
    if not termes:
        return []
    postings_lists = [set(index_inverse.get(t, {}).get("postings", {}).keys()) for t in termes]
    res = postings_lists[0]
    for p in postings_lists[1:]:
        res = res.intersection(p)
    # Tri par ordre numerique de DocID (D1, D2, ..., D30) puis alphabetique si besoin
    return sorted(list(res), key=lambda d: (int(d[1:]) if d[1:].isdigit() else 0, d))


# =============================================================================
# EXERCICE 1 — Statistiques de longueur
# =============================================================================

# Calcule la longueur (en termes indexes) de chaque document et la moyenne avgdl.
# doc_len est un dict {doc_id: longueur} pour un acces direct en O(1) lors du scoring.
def construire_stats(documents, use_stopwords=True):
    doc_len = {}
    for doc_id, texte in documents.items():
        doc_len[doc_id] = len(preprocess(texte, use_stopwords=use_stopwords))
    avgdl = sum(doc_len.values()) / len(doc_len) if doc_len else 0.0
    return doc_len, avgdl


# =============================================================================
# EXERCICE 2 — IDF de BM25
# =============================================================================

# Calcule l'IDF variante Lucene (toujours positive) utilisee par BM25
def idf_bm25(terme, index_inverse, N):
    if terme not in index_inverse:
        return 0.0
    df = index_inverse[terme]["df"]
    return math.log(1 + (N - df + 0.5) / (df + 0.5))


# Calcule l'IDF originale de Robertson-Sparck Jones pour comparaison
def idf_rsj(terme, index_inverse, N):
    if terme not in index_inverse:
        return 0.0
    df = index_inverse[terme]["df"]
    return math.log((N - df + 0.5) / (df + 0.5))


# =============================================================================
# EXERCICE 3 — Score BM25 par parcours des postings
# =============================================================================

# Recherche BM25 en approche term-at-a-time : ne parcourt que les postings des termes de la requete.
# Utilise un dictionnaire d'accumulateurs scores {doc_id: score} et un dict contribs pour tracer chaque terme.
def bm25_search(query, documents, index_inverse, doc_len, avgdl, N, k1=1.2, b=0.75, k=5, use_stopwords=True):
    scores = {}
    contribs = {}
    for t in preprocess(query, use_stopwords=use_stopwords):
        if t not in index_inverse:
            continue
        idf = idf_bm25(t, index_inverse, N)
        for doc_id, info in index_inverse[t]["postings"].items():
            tf = info["tf"]
            K = k1 * (1 - b + b * (doc_len[doc_id] / avgdl))
            part = idf * (tf * (k1 + 1)) / (tf + K) if (tf + K) > 0 else 0.0
            scores[doc_id] = scores.get(doc_id, 0.0) + part
            if doc_id not in contribs:
                contribs[doc_id] = {}
            contribs[doc_id][t] = contribs[doc_id].get(t, 0.0) + part

    results = [(doc_id, sc, documents[doc_id], contribs[doc_id]) for doc_id, sc in scores.items()]
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:k]


def afficher_topk_bm25(query, resultats):
    print(f"\nQuery > {query}")
    print(f"{'Rank':<5} {'DocID':<6} {'Score':<8} {'Document'}")
    print("-" * 65)
    for rang, (doc_id, score, texte, _) in enumerate(resultats, 1):
        print(f"{rang:<5} {doc_id:<6} {score:<8.4f} {texte}")


# =============================================================================
# EXERCICE 9 — Metriques d'evaluation (implementees a la main)
# =============================================================================

# Proportion de documents pertinents (grade >= 1) parmi les k premiers retournes
def precision_at_k(ranking, qrels_q, k):
    if k <= 0:
        return 0.0
    top_k = ranking[:k]
    nb_rel = sum(1 for doc_id in top_k if qrels_q.get(doc_id, 0) >= 1)
    return nb_rel / k


# Proportion de documents pertinents retrouves dans le top-k par rapport au total des pertinents
def recall_at_k(ranking, qrels_q, k):
    rel_docs = {d for d, g in qrels_q.items() if g >= 1}
    if not rel_docs:
        return 0.0
    top_k = ranking[:k]
    nb_rel = sum(1 for doc_id in top_k if doc_id in rel_docs)
    return nb_rel / len(rel_docs)


# Precision moyenne (AP) sur la liste ordonnee ranking
def average_precision(ranking, qrels_q):
    rel_docs = {d for d, g in qrels_q.items() if g >= 1}
    if not rel_docs:
        return 0.0
    somme_prec = 0.0
    nb_trouves = 0
    for i, doc_id in enumerate(ranking, 1):
        if doc_id in rel_docs:
            nb_trouves += 1
            somme_prec += nb_trouves / i
    return somme_prec / len(rel_docs)


# Gain cumule normalise au rang k (prend en compte les grades 0, 1, 2)
def ndcg_at_k(ranking, qrels_q, k):
    dcg = 0.0
    for i, doc_id in enumerate(ranking[:k], 1):
        grade = qrels_q.get(doc_id, 0)
        dcg += grade / math.log2(i + 1)

    grades_ideaux = sorted(qrels_q.values(), reverse=True)[:k]
    idcg = 0.0
    for i, grade in enumerate(grades_ideaux, 1):
        idcg += grade / math.log2(i + 1)

    if idcg == 0:
        return 0.0
    return dcg / idcg


# Evalue un modele sur un ensemble de requetes et retourne les moyennes (P@5, R@5, MAP, nDCG@5)
def evaluer_modele(modele_fn, queries, qrels, k=5):
    p_list, r_list, ap_list, ndcg_list = [], [], [], []
    par_requete = {}
    for qid, qtext in queries.items():
        qrels_q = qrels.get(qid, {})
        ranking = modele_fn(qtext)
        p = precision_at_k(ranking, qrels_q, k)
        r = recall_at_k(ranking, qrels_q, k)
        ap = average_precision(ranking, qrels_q)
        ndcg = ndcg_at_k(ranking, qrels_q, k)
        p_list.append(p)
        r_list.append(r)
        ap_list.append(ap)
        ndcg_list.append(ndcg)
        par_requete[qid] = {"P@5": p, "R@5": r, "AP": ap, "nDCG@5": ndcg}

    n = len(queries)
    return {
        "P@5": sum(p_list) / n,
        "R@5": sum(r_list) / n,
        "MAP": sum(ap_list) / n,
        "nDCG@5": sum(ndcg_list) / n,
        "details": par_requete
    }


# =============================================================================
# EXERCICE 11 (Bonus) — Pseudo-relevance feedback (PRF)
# =============================================================================

# Etend la requete avec les e meilleurs termes TF-IDF issus des m premiers documents BM25
def bm25_prf_search(query, documents, index_inverse, doc_len, avgdl, N, k1=1.2, b=0.75, k=5, m=3, e=5, alpha=0.5):
    res_init = bm25_search(query, documents, index_inverse, doc_len, avgdl, N, k1=k1, b=b, k=m)
    F = [doc_id for doc_id, _, _, _ in res_init]
    q_terms = set(preprocess(query))

    # Score cumulatif TF-IDF des termes candidats dans F
    candidats = {}
    for doc_id in F:
        for t in set(preprocess(documents[doc_id])):
            if t not in q_terms:
                candidats[t] = candidats.get(t, 0.0) + poids_tfidf(t, doc_id, index_inverse, N)

    E = [t for t, _ in sorted(candidats.items(), key=lambda x: x[1], reverse=True)[:e]]

    # Score initial sur tous les documents
    scores = {}
    for t in preprocess(query):
        if t not in index_inverse:
            continue
        idf = idf_bm25(t, index_inverse, N)
        for doc_id, info in index_inverse[t]["postings"].items():
            tf = info["tf"]
            K = k1 * (1 - b + b * (doc_len[doc_id] / avgdl))
            scores[doc_id] = scores.get(doc_id, 0.0) + idf * (tf * (k1 + 1)) / (tf + K)

    # Ajout pondere par alpha des termes d'expansion
    for t in E:
        if t not in index_inverse:
            continue
        idf = idf_bm25(t, index_inverse, N)
        for doc_id, info in index_inverse[t]["postings"].items():
            tf = info["tf"]
            K = k1 * (1 - b + b * (doc_len[doc_id] / avgdl))
            scores[doc_id] = scores.get(doc_id, 0.0) + alpha * idf * (tf * (k1 + 1)) / (tf + K)

    results = [(doc_id, sc, documents[doc_id]) for doc_id, sc in scores.items()]
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:k], E


# =============================================================================
# EXECUTION DES EXERCICES
# =============================================================================

if __name__ == "__main__":
    documents = charger_tsv("documents.tsv")
    queries = charger_tsv("queries.tsv")
    qrels = charger_qrels("qrels.tsv")

    N = len(documents)
    index_inverse = construire_index_enrichi(documents)
    vocabulary = sorted(index_inverse.keys())

    # -------------------------------------------------------------------------
    # EXERCICE 1 : Statistiques de longueur
    # -------------------------------------------------------------------------
    print("=" * 70)
    print("EXERCICE 1 : Statistiques de longueur")
    print("=" * 70)
    doc_len, avgdl = construire_stats(documents)
    print(f"Nombre de documents N = {N}, avgdl = {avgdl:.4f}")

    tris_len = sorted(doc_len.items(), key=lambda x: (x[1], x[0]))
    print("\n5 documents les plus courts :")
    for d, l in tris_len[:5]:
        print(f"  {d:<4} (|D|={l}) : {documents[d][:60]}")
    print("\n5 documents les plus longs :")
    for d, l in tris_len[-5:][::-1]:
        print(f"  {d:<4} (|D|={l}) : {documents[d][:60]}")

    print("\nQ: |D| sur texte brut ou apres pretraitement ?")
    print("R: Apres pretraitement, car seuls les termes indexes participent au score BM25")
    print("   (les stopwords supprimes ne doivent pas gonfler |D| et penaliser le document).")

    # -------------------------------------------------------------------------
    # EXERCICE 2 : IDF de BM25
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("EXERCICE 2 : IDF de BM25 vs TF-IDF et RSJ")
    print("=" * 70)
    termes_test = ["information", "retrieval", "vector", "boolean", "search", "bm25", "blockchain"]
    print(f"{'Terme':<15} {'DF':<5} {'IDF TF-IDF':<12} {'IDF BM25':<12} {'IDF RSJ'}")
    print("-" * 58)
    for t in termes_test:
        df = index_inverse[t]["df"]
        print(f"{t:<15} {df:<5} {calculer_idf(t, index_inverse, N):<12.4f} {idf_bm25(t, index_inverse, N):<12.4f} {idf_rsj(t, index_inverse, N):.4f}")

    print("\nQ: Quand IDF_RSJ devient-elle negative et pourquoi est-ce genant ?")
    print("R: Elle devient negative quand (N - df + 0.5)/(df + 0.5) < 1, soit df > N/2.")
    print("   En ranking, un IDF negatif penalise un document qui contient le terme")
    print("   recherche par rapport a un document qui ne le contient pas.")

    # -------------------------------------------------------------------------
    # EXERCICE 3 : Score BM25 par parcours des postings
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("EXERCICE 3 : Score BM25 (parcours des postings)")
    print("=" * 70)
    q5_ids = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    for qid in q5_ids:
        rq = queries[qid]
        res = bm25_search(rq, documents, index_inverse, doc_len, avgdl, N, k1=1.2, b=0.75, k=5)
        afficher_topk_bm25(rq, res)

    print("\nComparaison du nombre de documents visites (BM25 postings vs Cosinus TP3) :")
    print(f"{'Requete':<32} {'Docs visites BM25':<20} {'Docs visites Cosinus'}")
    print("-" * 70)
    for qid in q5_ids:
        rq = queries[qid]
        docs_touches = len(bm25_search(rq, documents, index_inverse, doc_len, avgdl, N, k=N))
        print(f"{rq:<32} {docs_touches:<20} {N}")

    print("\nQ1: Terme repete dans la requete ?")
    print("R1: Parcourir preprocess(query) ajoute la contribution a chaque occurrence (poids")
    print("    proportionnel a tf_q). C'est le choix retenu ici comme dans la somme sur t in Q.")

    # -------------------------------------------------------------------------
    # EXERCICE 4 : Verification sur l'exercice guide du cours
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("EXERCICE 4 : Verification sur le mini-corpus du cours")
    print("=" * 70)
    corpus_cours = {
        "D1": "information retrieval systems",
        "D2": "information retrieval models vector",
        "D3": "boolean retrieval model",
        "D4": "vector space model information"
    }
    idx_cours = construire_index_enrichi(corpus_cours, use_stopwords=False)
    dl_cours, avgdl_cours = construire_stats(corpus_cours, use_stopwords=False)
    q_cours = "information retrieval model"

    res_cours = bm25_search(q_cours, corpus_cours, idx_cours, dl_cours, avgdl_cours, 4, k1=1.2, b=0.75, k=4, use_stopwords=False)
    scores_cours = {d: sc for d, sc, _, _ in res_cours}
    contribs_cours = {d: c for d, _, _, c in res_cours}

    attendus = {"D3": 1.1150, "D4": 0.9919, "D1": 0.7576, "D2": 0.6740}
    print(f"{'Doc':<5} {'Score obtenu':<14} {'Attendu':<10} {'Rang'}")
    print("-" * 40)
    for rang, (d, sc, _, _) in enumerate(res_cours, 1):
        print(f"{d:<5} {sc:<14.4f} {attendus[d]:<10.4f} {rang}")
        assert abs(sc - attendus[d]) < 1e-3, f"Ecart trop grand pour {d}: {sc}"
    print("[OK] Test unitaire du mini-corpus reussi !")

    KD3 = 1.2 * (1 - 0.75 + 0.75 * (dl_cours["D3"] / avgdl_cours))
    print(f"\nDetail pour D3 : avgdl = {avgdl_cours:.4f}, |D3| = {dl_cours['D3']}, K_D3 = {KD3:.4f}")
    for t in preprocess(q_cours, use_stopwords=False):
        idf_t = idf_bm25(t, idx_cours, 4)
        c_t = contribs_cours["D3"].get(t, 0.0)
        print(f"  terme '{t:<11}' : IDF = {idf_t:.4f}, contribution = {c_t:.4f}")

    # Comparaison avec rank_bm25
    tokenized_cours = [preprocess(corpus_cours[d], use_stopwords=False) for d in ["D1", "D2", "D3", "D4"]]
    bm25_lib = BM25Okapi(tokenized_cours, k1=1.2, b=0.75)
    scores_lib = bm25_lib.get_scores(preprocess(q_cours, use_stopwords=False))
    print("\nComparaison avec rank_bm25 (BM25Okapi) :")
    for d, s_lib in zip(["D1", "D2", "D3", "D4"], scores_lib):
        print(f"  {d} : notre BM25 = {scores_cours[d]:.4f} | rank_bm25 = {s_lib:.4f}")
    print("Explication de l'ecart : BM25Okapi utilise l'IDF RSJ ln((N - df + 0.5)/(df + 0.5))")
    print("avec plancher epsilon*moyenne_idf quand df >= N/2 (ici 'information' a df=3 sur N=4),")
    print("tandis que notre formule utilise l'IDF Lucene ln(1 + (N - df + 0.5)/(df + 0.5)).")

    # -------------------------------------------------------------------------
    # EXERCICE 5 : Saturation du TF (parametre k1)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("EXERCICE 5 : Saturation du TF (parametre k1)")
    print("=" * 70)
    k1_vals = [0, 0.5, 1.2, 2, 10]
    docs_k1 = ["D26", "D27", "D28"]
    idf_bc = idf_bm25("blockchain", index_inverse, N)

    print(f"{'k1':<6} {'Doc':<5} {'tf':<4} {'TF_sat':<10} {'Score BM25'}")
    print("-" * 42)
    for k1 in k1_vals:
        for d in docs_k1:
            tf = index_inverse["blockchain"]["postings"][d]["tf"]
            K = k1 * (1 - 0.75 + 0.75 * (doc_len[d] / avgdl))
            tf_sat = (tf * (k1 + 1)) / (tf + K) if (tf + K) > 0 else 0.0
            sc = idf_bc * tf_sat
            print(f"{k1:<6} {d:<5} {tf:<4} {tf_sat:<10.4f} {sc:.4f}")

    # Graphique matplotlib pour Ex 5 (avec |D| = avgdl -> K_D = k1)
    tf_range = list(range(0, 31))
    plt.figure(figsize=(8, 5))
    couleurs = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for k1, col in zip(k1_vals, couleurs):
        y = []
        for tf in tf_range:
            if tf == 0:
                y.append(0.0)
            elif k1 == 0:
                y.append(1.0)
            else:
                y.append((tf * (k1 + 1)) / (tf + k1))
        plt.plot(tf_range, y, label=f"k1 = {k1}", color=col)
        plt.axhline(y=k1 + 1, color=col, linestyle="--", alpha=0.5)

    tf_brut_tp3 = [0.0 if tf == 0 else (1 + math.log10(tf)) for tf in tf_range]
    plt.plot(tf_range, tf_brut_tp3, label="TF brut TP3 (1 + log10(tf))", color="black", linewidth=2)
    plt.xlabel("tf")
    plt.ylabel("Composante TF")
    plt.title("Saturation de la composante TF en fonction de k1")
    plt.legend(loc="upper left", fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "fig_ex5_k1.png"), dpi=150)
    plt.close()

    print("\nQ: Score quand k1 = 0 et limite quand k1 -> +infini ?")
    print("R: Quand k1=0, K_D=0 donc TF_sat=1 pour tout tf>=1 : le score vaut somme des IDF(t)")
    print("   (presence/absence binaire ponderee par IDF). Quand k1 -> inf, TF_sat tend vers")
    print("   tf / (1 - b + b*|D|/avgdl) : plus de saturation, croissance lineaire en tf.")

    # -------------------------------------------------------------------------
    # EXERCICE 6 : Normalisation de longueur (parametre b)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("EXERCICE 6 : Normalisation de longueur (parametre b)")
    print("=" * 70)
    b_vals = [0, 0.25, 0.5, 0.75, 1]
    ratios = []
    print(f"{'b':<6} {'K_court':<9} {'TF_court':<9} {'Sc_court':<10} {'K_long':<9} {'TF_long':<9} {'Sc_long':<10} {'rho(b)'}")
    print("-" * 76)
    tf_c = index_inverse["blockchain"]["postings"]["D29"]["tf"]
    tf_l = index_inverse["blockchain"]["postings"]["D30"]["tf"]
    for b in b_vals:
        Kc = 1.2 * (1 - b + b * (doc_len["D29"] / avgdl))
        Kl = 1.2 * (1 - b + b * (doc_len["D30"] / avgdl))
        tf_sat_c = (tf_c * 2.2) / (tf_c + Kc)
        tf_sat_l = (tf_l * 2.2) / (tf_l + Kl)
        sc_c = idf_bc * tf_sat_c
        sc_l = idf_bc * tf_sat_l
        rho = sc_c / sc_l
        ratios.append(rho)
        print(f"{b:<6} {Kc:<9.4f} {tf_sat_c:<9.4f} {sc_c:<10.4f} {Kl:<9.4f} {tf_sat_l:<9.4f} {sc_l:<10.4f} {rho:.4f}")

    plt.figure(figsize=(7, 4))
    plt.plot(b_vals, ratios, marker="o", color="#2ca02c")
    plt.xlabel("Parametre b")
    plt.ylabel("Ratio rho(b) = score(D_court) / score(D_long)")
    plt.title("Effet du parametre b sur le ratio document court / document long")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "fig_ex6_b.png"), dpi=150)
    plt.close()

    print("\nQ: Valeur de b insensible a la longueur ? Quand un long doc merite un bon score ?")
    print("R: b = 0 rend BM25 insensible a la longueur (rho(0) = 1). Un long document merite un bon")
    print("   score lorsqu'il traite plusieurs sujets distincts (portee large) : sa longueur vient")
    print("   d'autres themes, contrairement a un document qui repete inutilement le meme mot.")

    # -------------------------------------------------------------------------
    # EXERCICE 7 : BM25 contre TF-IDF + cosinus
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("EXERCICE 7 : Comparaison BM25 vs TF-IDF + cosinus")
    print("=" * 70)
    all_docs_ids = list(documents.keys())

    for qid in q5_ids:
        rq = queries[qid]
        res_tf = search_tfidf(rq, documents, index_inverse, vocabulary, N, k=5)
        res_bm = bm25_search(rq, documents, index_inverse, doc_len, avgdl, N, k1=1.2, b=0.75, k=5)

        print(f"\nQuery > {rq}")
        print(f"{'Rank':<5}| {'TF-IDF cosinus':<20}| {'BM25 (k1=1.2, b=0.75)'}")
        print("-----+---------------------+----------------------")
        for i in range(5):
            tf_str = f"{res_tf[i][0]:<4} {res_tf[i][1]:.4f}" if i < len(res_tf) else "-"
            bm_str = f"{res_bm[i][0]:<4} {res_bm[i][1]:.4f}" if i < len(res_bm) else "-"
            print(f"{i+1:<5}| {tf_str:<20}| {bm_str}")

        communs = set(d for d, _, _ in res_tf).intersection(set(d for d, _, _, _ in res_bm))

        # Classements complets sur les N documents pour Spearman (scores bruts pour gerer les ex-aequo a 0)
        full_tf = dict((d, s) for d, s, _ in search_tfidf(rq, documents, index_inverse, vocabulary, N, k=N))
        full_bm = dict((d, s) for d, s, _, _ in bm25_search(rq, documents, index_inverse, doc_len, avgdl, N, k=N))

        scores_tf_vec = [full_tf.get(d, 0.0) for d in all_docs_ids]
        scores_bm_vec = [full_bm.get(d, 0.0) for d in all_docs_ids]
        rho_s, _ = spearmanr(scores_tf_vec, scores_bm_vec)

        ordre_tf = sorted(all_docs_ids, key=lambda d: (-full_tf.get(d, 0.0), d))
        ordre_bm = sorted(all_docs_ids, key=lambda d: (-full_bm.get(d, 0.0), d))

        # Document dont le rang change le plus (parmi les documents retrouves)
        candidats_shift = set(full_tf.keys()).union(set(full_bm.keys()))
        max_doc = max(candidats_shift, key=lambda d: abs(ordre_tf.index(d) - ordre_bm.index(d)))
        r_tf = ordre_tf.index(max_doc) + 1
        r_bm = ordre_bm.index(max_doc) + 1
        print(f"Docs communs Top-5 : {len(communs)} {sorted(communs)} | Spearman rho_s = {rho_s:.4f}")
        print(f"Plus grand ecart de rang : {max_doc} (TF-IDF rang {r_tf} -> BM25 rang {r_bm}, |D|={doc_len[max_doc]}, avgdl={avgdl:.1f})")

    print("\nQ: Pourquoi ne pas comparer directement cosinus (0.51) et BM25 (3.44) ?")
    print("R: Le cosinus est normalise dans [0, 1] alors que BM25 est non borne. On compare")
    print("   les rangs produits par chaque modele et les metriques d'evaluation (P@k, MAP, nDCG).")

    # -------------------------------------------------------------------------
    # EXERCICE 8 & 9 : Jugements de pertinence et Metriques d'evaluation
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("EXERCICE 8 & 9 : Jugements (qrels) et Metriques d'evaluation")
    print("=" * 70)
    print(f"Requetes chargees : {len(queries)}, Requetes jugees : {len(qrels)}")
    print("Q: Pourquoi juger a partir des resultats d'un modele le favoriserait-il ?")
    print("R: Cela cree un biais de confirmation/selection : on ne note que les documents")
    print("   remontes par ce modele et on ignore d'autres documents pertinents absents de son Top-k.")

    # Test unitaire obligatoire (Exercice 9)
    qrels_unit = {"A": 2, "B": 2, "C": 1, "D": 1}
    ranking_unit = ["A", "X", "C", "B", "Y"]
    p5_u = precision_at_k(ranking_unit, qrels_unit, 5)
    r5_u = recall_at_k(ranking_unit, qrels_unit, 5)
    ap_u = average_precision(ranking_unit, qrels_unit)
    ndcg_u = ndcg_at_k(ranking_unit, qrels_unit, 5)
    print(f"\nTest unitaire metriques : P@5={p5_u:.4f}, R@5={r5_u:.4f}, AP={ap_u:.4f}, nDCG@5={ndcg_u:.4f}")
    assert abs(p5_u - 0.6000) < 1e-4
    assert abs(r5_u - 0.7500) < 1e-4
    assert abs(ap_u - 0.6042) < 1e-4
    assert abs(ndcg_u - 0.8017) < 1e-4
    print("[OK] Test unitaire des metriques reussi !")

    # Evaluation des 3 modeles sur toutes les requetes
    ev_bool = evaluer_modele(lambda q: recherche_booleenne_and(q, index_inverse), queries, qrels)
    ev_tfidf = evaluer_modele(lambda q: [d for d, _, _ in search_tfidf(q, documents, index_inverse, vocabulary, N, k=N)], queries, qrels)
    ev_bm25 = evaluer_modele(lambda q: [d for d, _, _, _ in bm25_search(q, documents, index_inverse, doc_len, avgdl, N, k1=1.2, b=0.75, k=N)], queries, qrels)

    print("\nTableau comparatif sur les 8 requetes (Booleen AND trie par DocID croissant) :")
    print(f"{'Modele':<20} {'P@5':<10} {'R@5':<10} {'MAP':<10} {'nDCG@5'}")
    print("-" * 58)
    for nom, ev in [("Booleen AND", ev_bool), ("TF-IDF + cosinus", ev_tfidf), ("BM25 (1.2 ; 0.75)", ev_bm25)]:
        print(f"{nom:<20} {ev['P@5']:<10.4f} {ev['R@5']:<10.4f} {ev['MAP']:<10.4f} {ev['nDCG@5']:.4f}")

    print("\nDetail AP et nDCG@5 par requete (TF-IDF vs BM25) :")
    for qid in queries:
        ap_tf = ev_tfidf["details"][qid]["AP"]
        ap_bm = ev_bm25["details"][qid]["AP"]
        nd_tf = ev_tfidf["details"][qid]["nDCG@5"]
        nd_bm = ev_bm25["details"][qid]["nDCG@5"]
        print(f"  {qid} ({queries[qid]:<38}) : TF-IDF AP={ap_tf:.4f} nDCG={nd_tf:.4f} | BM25 AP={ap_bm:.4f} nDCG={nd_bm:.4f}")

    print("\nQ1: Pourquoi P@5 ne suffit-il pas ? Exemple meme P@5 mais AP different ?")
    print("R1: P@5 ignore le rang exact dans le Top-5. Pour |Rel|=2, [1,1,0,0,0] et [0,0,0,1,1]")
    print("    ont tous deux P@5=0.40 mais AP=1.00 contre AP=0.325.")
    print("Q2: Que mesure nDCG que AP ne mesure pas ?")
    print("R2: nDCG tient compte de la pertinence graduee (grade 2 > grade 1), pas seulement binaire.")
    print("Q3: Requete ou TF-IDF bat BM25 ?")
    print("R3: Sur Q5 ('boolean retrieval search'), TF-IDF obtient AP=0.7875 contre 0.7708 pour BM25 :")
    print("    BM25 sur-penalise D10 (|D|=8) par rapport au document court D6 (|D|=6, non pertinent).")

    # -------------------------------------------------------------------------
    # EXERCICE 10 : Optimisation de k1 et b (Grid Search + Train/Test)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("EXERCICE 10 : Optimisation de (k1, b)")
    print("=" * 70)
    grille_k1 = [0.5, 0.8, 1.2, 1.6, 2.0]
    grille_b = [0.0, 0.25, 0.5, 0.75, 1.0]

    matrice_map = []
    for k1 in grille_k1:
        ligne = []
        for b in grille_b:
            ev = evaluer_modele(
                lambda q, k1=k1, b=b: [d for d, _, _, _ in bm25_search(q, documents, index_inverse, doc_len, avgdl, N, k1=k1, b=b, k=N)],
                queries, qrels
            )
            ligne.append(ev["MAP"])
        matrice_map.append(ligne)

    # Sauvegarde de la carte de chaleur
    val_min = min(min(r) for r in matrice_map)
    val_max = max(max(r) for r in matrice_map)
    seuil = (val_min + val_max) / 2
    plt.figure(figsize=(7, 5))
    plt.imshow(matrice_map, cmap="YlGnBu", aspect="auto")
    plt.colorbar(label="MAP (8 requetes)")
    plt.xticks(range(len(grille_b)), [str(b) for b in grille_b])
    plt.yticks(range(len(grille_k1)), [str(k1) for k1 in grille_k1])
    plt.xlabel("b")
    plt.ylabel("k1")
    plt.title("Recherche en grille (k1, b) - MAP globale")
    for i in range(len(grille_k1)):
        for j in range(len(grille_b)):
            v = matrice_map[i][j]
            txt_col = "white" if v > seuil else "black"
            plt.text(j, i, f"{v:.4f}", ha="center", va="center", color=txt_col, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "fig_ex10_heatmap.png"), dpi=150)
    plt.close()

    # Separation apprentissage (Q1..Q5) / test (Q6..Q8)
    q_train = {qid: queries[qid] for qid in ["Q1", "Q2", "Q3", "Q4", "Q5"]}
    q_test = {qid: queries[qid] for qid in ["Q6", "Q7", "Q8"]}

    best_pair = None
    best_train_map = -1.0
    for k1 in grille_k1:
        for b in grille_b:
            ev_tr = evaluer_modele(
                lambda q, k1=k1, b=b: [d for d, _, _, _ in bm25_search(q, documents, index_inverse, doc_len, avgdl, N, k1=k1, b=b, k=N)],
                q_train, qrels
            )
            if ev_tr["MAP"] > best_train_map:
                best_train_map = ev_tr["MAP"]
                best_pair = (k1, b)

    def_train = evaluer_modele(lambda q: [d for d, _, _, _ in bm25_search(q, documents, index_inverse, doc_len, avgdl, N, k1=1.2, b=0.75, k=N)], q_train, qrels)["MAP"]
    def_test = evaluer_modele(lambda q: [d for d, _, _, _ in bm25_search(q, documents, index_inverse, doc_len, avgdl, N, k1=1.2, b=0.75, k=N)], q_test, qrels)["MAP"]
    best_test = evaluer_modele(lambda q: [d for d, _, _, _ in bm25_search(q, documents, index_inverse, doc_len, avgdl, N, k1=best_pair[0], b=best_pair[1], k=N)], q_test, qrels)["MAP"]

    print(f"\nMeilleur couple sur apprentissage : k1={best_pair[0]}, b={best_pair[1]}")
    print(f"{'Configuration':<25} {'MAP apprentissage':<20} {'MAP test'}")
    print("-" * 55)
    print(f"{'Defaut (1.2 ; 0.75)':<25} {def_train:<20.4f} {def_test:.4f}")
    print(f"{f'Meilleur ({best_pair[0]} ; {best_pair[1]})':<25} {best_train_map:<20.4f} {best_test:.4f}")
    print("\nQ: Risque de sur-apprentissage et validite sur 8 requetes ?")
    print("R: Regler (k1, b) sur les requetes de test provoque du sur-apprentissage (parametres")
    print("   ajustes au bruit du jeu). Sur 8 requetes seulement, un gain de MAP est fragile")
    print("   (chaque requete pese 12.5% et le meilleur couple en train n'ameliore pas le test).")

    # -------------------------------------------------------------------------
    # EXERCICE 11 (Bonus) : Pseudo-relevance feedback
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("EXERCICE 11 (Bonus) : Pseudo-relevance feedback (m=3, e=5, alpha=0.5)")
    print("=" * 70)
    aps_prf = []
    for qid, rq in queries.items():
        res_prf, ajoutes = bm25_prf_search(rq, documents, index_inverse, doc_len, avgdl, N, k=N, m=3, e=5, alpha=0.5)
        ranking_prf = [d for d, _, _ in res_prf]
        ap_avant = ev_bm25["details"][qid]["AP"]
        ap_apres = average_precision(ranking_prf, qrels[qid])
        aps_prf.append(ap_apres)
        print(f"  {qid} : AP {ap_avant:.4f} -> {ap_apres:.4f} | termes ajoutes : {ajoutes}")
    print(f"\nMAP BM25 sans expansion : {ev_bm25['MAP']:.4f}")
    print(f"MAP BM25 avec PRF       : {sum(aps_prf)/len(aps_prf):.4f}")
    print("\nQ: Aide vs query drift et lien avec 'voiture / automobile' ?")
    print("R: Le PRF enrichit le vocabulaire (reduit le vocabulary mismatch 'voiture/automobile'")
    print("   si les top-m sont pertinents), mais si des mots hors-sujet apparaissent dans les")
    print("   top-m (ex: 'bm25' sur Q1), cela introduit une derive de requete (query drift).")

    # -------------------------------------------------------------------------
    # EXERCICE 12 : FIGL SEARCH ENGINE V3
    # -------------------------------------------------------------------------
    print("\n" + "=" * 40)
    print("        FIGL SEARCH ENGINE V3")
    print("=" * 40)
    print(f"Documents indexed : {N}")
    print(f"Vocabulary size   : {len(vocabulary)}")
    print(f"avgdl             : {avgdl:.4f}")
    print("Model : [1] TF-IDF cosinus [2] BM25 [3] Booleen AND")
    print("Commandes : :model 2 :k 5 :params 1.2 0.75 :eval :quit")
    print("-" * 40)

    modele_courant = 2
    k_courant = 5
    k1_courant = 1.2
    b_courant = 0.75

    while True:
        try:
            ligne = input("\nQuery > ").strip()
            if not ligne or ligne == ":quit":
                break
            if ligne.startswith(":model"):
                parties = ligne.split()
                if len(parties) == 2 and parties[1] in ["1", "2", "3"]:
                    modele_courant = int(parties[1])
                    print(f"Modele actif : {modele_courant}")
                continue
            if ligne.startswith(":k"):
                parties = ligne.split()
                if len(parties) == 2 and parties[1] in ["3", "5", "10"]:
                    k_courant = int(parties[1])
                    print(f"Top-k actif : {k_courant}")
                continue
            if ligne.startswith(":params"):
                parties = ligne.split()
                if len(parties) == 3:
                    k1_courant = float(parties[1])
                    b_courant = float(parties[2])
                    print(f"Parametres BM25 : k1={k1_courant}, b={b_courant}")
                continue
            if ligne == ":eval":
                if modele_courant == 1:
                    ev = evaluer_modele(lambda q: [d for d, _, _ in search_tfidf(q, documents, index_inverse, vocabulary, N, k=N)], queries, qrels)
                elif modele_courant == 2:
                    ev = evaluer_modele(lambda q: [d for d, _, _, _ in bm25_search(q, documents, index_inverse, doc_len, avgdl, N, k1=k1_courant, b=b_courant, k=N)], queries, qrels)
                else:
                    ev = evaluer_modele(lambda q: recherche_booleenne_and(q, index_inverse), queries, qrels)
                print(f"Evaluation sur qrels.tsv -> P@5 = {ev['P@5']:.4f} | MAP = {ev['MAP']:.4f} | nDCG@5 = {ev['nDCG@5']:.4f}")
                continue

            if modele_courant == 1:
                res = search_tfidf(ligne, documents, index_inverse, vocabulary, N, k=k_courant)
                for rang, (d, sc, txt) in enumerate(res, 1):
                    print(f"{rang}. {d} score = {sc:.4f}")
                    print(f"   {txt}")
            elif modele_courant == 2:
                res = bm25_search(ligne, documents, index_inverse, doc_len, avgdl, N, k1=k1_courant, b=b_courant, k=k_courant)
                for rang, (d, sc, txt, c) in enumerate(res, 1):
                    details = " | ".join(f"{t}: {val:.2f}" for t, val in c.items())
                    print(f"{rang}. {d} score = {sc:.4f}")
                    print(f"   {txt}")
                    print(f"   [{details}]")
            else:
                res = recherche_booleenne_and(ligne, index_inverse)[:k_courant]
                for rang, d in enumerate(res, 1):
                    print(f"{rang}. {d}")
                    print(f"   {documents[d]}")
        except (EOFError, KeyboardInterrupt):
            break
