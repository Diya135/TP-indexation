import math
from corpus import CORPUS
from partie_a import tf_sat


# Tokenisation simple par split() pour rester verifiable a la main
def tokenize(texte):
    return texte.split()


# Calcule l'IDF de BM25 (variante Lucene toujours positive)
def idf_bm25(terme, docs_tokens):
    N = len(docs_tokens)
    df = sum(1 for toks in docs_tokens.values() if terme in toks)
    return math.log(1 + (N - df + 0.5) / (df + 0.5))


# Score TF-IDF lineaire : somme sur t in Q de tf(t, D) * IDF(t)
def score_tfidf(query_tokens, doc_tokens, idfs):
    return sum(doc_tokens.count(t) * idfs[t] for t in query_tokens)


# Score BM25 complet : somme sur t in Q de IDF(t) * TF_sat(t, D)
def score_bm25(query_tokens, doc_tokens, avgdl, idfs, k1=1.2, b=0.75):
    dl = len(doc_tokens)
    return sum(idfs[t] * tf_sat(doc_tokens.count(t), k1=k1, b=b, dl=dl, avgdl=avgdl) for t in query_tokens)


def executer_b2(docs_tokens, query_tokens):
    avgdl = sum(len(toks) for toks in docs_tokens.values()) / len(docs_tokens)
    idfs = {t: idf_bm25(t, docs_tokens) for t in query_tokens}

    print("=" * 65)
    print("PARTIE B - B2 : TF-IDF vs BM25 (k1=1.2, b=0.75)")
    print("=" * 65)
    print("Longueurs |D| :", {d: len(t) for d, t in docs_tokens.items()})
    print(f"avgdl = {avgdl:.2f}")
    for t in query_tokens:
        df = sum(1 for toks in docs_tokens.values() if t in toks)
        print(f"IDF({t}) [df={df}] = {idfs[t]:.4f}")

    res_tfidf = sorted(
        [(d, score_tfidf(query_tokens, toks, idfs)) for d, toks in docs_tokens.items()],
        key=lambda x: x[1], reverse=True
    )
    res_bm25 = sorted(
        [(d, score_bm25(query_tokens, toks, avgdl, idfs, k1=1.2, b=0.75)) for d, toks in docs_tokens.items()],
        key=lambda x: x[1], reverse=True
    )

    print("\nClassement TF-IDF :")
    for r, (d, sc) in enumerate(res_tfidf, 1):
        print(f"  {r}. {d} : {sc:.4f}")

    print("\nClassement BM25 :")
    for r, (d, sc) in enumerate(res_bm25, 1):
        print(f"  {r}. {d} : {sc:.4f}")

    print("\nAnalyse : TF-IDF met D1 (le spam) en tete a cause des 20 repetitions.")
    print("BM25 met D2 en tete (contient les deux termes de la requete), conforme au jugement humain.")
    return avgdl, idfs


if __name__ == "__main__":
    docs_tokens = {d: tokenize(txt) for d, txt in CORPUS.items()}
    query_tokens = tokenize("blockchain sécurité")

    # --- B2 ---
    avgdl, idfs = executer_b2(docs_tokens, query_tokens)

    # --- B3 ---
    print("\n" + "=" * 65)
    print("PARTIE B - B3 : Classement BM25 selon k1")
    print("=" * 65)
    k1_vals = [0.01, 0.5, 1.2, 2, 5, 10, 50]
    bascule = None
    for k1 in k1_vals:
        sc_d1 = score_bm25(query_tokens, docs_tokens["D1"], avgdl, idfs, k1=k1, b=0.75)
        sc_d2 = score_bm25(query_tokens, docs_tokens["D2"], avgdl, idfs, k1=k1, b=0.75)
        classement = sorted(
            [(d, score_bm25(query_tokens, toks, avgdl, idfs, k1=k1, b=0.75)) for d, toks in docs_tokens.items()],
            key=lambda x: x[1], reverse=True
        )
        ordre = [d for d, _ in classement]
        if bascule is None and sc_d1 > sc_d2:
            bascule = k1
        print(f"k1={k1:<5} -> D1={sc_d1:.4f}, D2={sc_d2:.4f} | classement: {ordre}")
    print(f"Le spam D1 repasse devant D2 a partir de k1 = {bascule} (saturation retardee comme vu en A3).")

    # --- B4 ---
    print("\n" + "=" * 65)
    print("PARTIE B - B4 : Variation du nombre de repetitions n dans D1 (k1=1.2)")
    print("=" * 65)
    borne_d1 = idfs["blockchain"] * (1.2 + 1)
    print(f"Borne theorique du score de D1 = IDF(blockchain) * (k1 + 1) = {borne_d1:.4f}")
    for n in [1, 5, 20, 100, 1000]:
        mod_corpus = dict(docs_tokens)
        mod_corpus["D1"] = ["blockchain"] * n
        avgdl_n = sum(len(toks) for toks in mod_corpus.values()) / len(mod_corpus)
        # L'IDF ne change pas car df reste 2 pour les deux termes
        s_d1 = score_bm25(query_tokens, mod_corpus["D1"], avgdl_n, idfs, k1=1.2, b=0.75)
        s_d2 = score_bm25(query_tokens, mod_corpus["D2"], avgdl_n, idfs, k1=1.2, b=0.75)
        print(f"n={n:<5} (avgdl={avgdl_n:<6.2f}) -> D1={s_d1:.4f} (< {borne_d1:.4f}), D2={s_d2:.4f}")
    print("Observation :")
    print("- Le score de D1 reste toujours strictement inferieur a la borne theorique.")
    print("- Le score de D2 augmente meme sans modification car avgdl augmente fortement,")
    print("  ce qui diminue |D2|/avgdl et donc le facteur de penalisation K_D2.")

    # --- B5 ---
    print("\n" + "=" * 65)
    print("PARTIE B - B5 : Effet conjoint de b et k1")
    print("=" * 65)
    for b in [0, 0.75, 1]:
        print(f"\n--- b = {b} ---")
        for k1 in k1_vals:
            sc_d1 = score_bm25(query_tokens, docs_tokens["D1"], avgdl, idfs, k1=k1, b=b)
            sc_d2 = score_bm25(query_tokens, docs_tokens["D2"], avgdl, idfs, k1=k1, b=b)
            gagnant = "D1" if sc_d1 > sc_d2 else "D2"
            print(f"  k1={k1:<5} -> D1={sc_d1:.4f}, D2={sc_d2:.4f} (1er: {gagnant})")
    print("\nAnalyse : l'effet de b est nettement moins fort que celui de k1 sur ce corpus")
    print(f"car les longueurs de D1 ({len(docs_tokens['D1'])}) et D2 ({len(docs_tokens['D2'])}) sont proches de avgdl ({avgdl:.2f}), alors que")
    print("leurs frequences tf (20 vs 2) sont tres differentes.")
