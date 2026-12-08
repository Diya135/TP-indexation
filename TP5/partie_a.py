import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Calcule la composante TF saturee de BM25.
# Si dl et avgdl ne sont pas fournis, on suppose |D| = avgdl (donc K_D = k1).
def tf_sat(tf, k1=1.2, b=0.75, dl=None, avgdl=None):
    if dl is None:
        K = k1
    else:
        K = k1 * (1 - b + b * dl / avgdl)
    if tf == 0:
        return 0.0
    return tf * (k1 + 1) / (tf + K)


if __name__ == "__main__":
    print("=" * 65)
    print("QUESTIONS VIDEO : A no nonsense intro to BM25")
    print("=" * 65)
    print("1. Que devient le score quand un mot est repete ?")
    print("   Il augmente au debut puis sature vers une asymptote (k1 + 1).")
    print("2. Quel parametre controle ce phenomene ?")
    print("   Le parametre k1.")
    print("3. Quel defaut de TF-IDF est corrige ?")
    print("   La croissance lineaire non bornee du TF (sensible au bourrage de mots-cles).")

    # --- A2 ---
    print("\n" + "=" * 65)
    print("PARTIE A - A2 : Tableau TF sature (k1 = 1.2)")
    print("=" * 65)
    k1 = 1.2
    borne = k1 + 1
    tfs = [1, 2, 3, 5, 10, 20, 50]
    print(f"{'tf':<6} {'TF sature':<12} {'Gain':<12} {'% de la borne (2.2)'}")
    print("-" * 52)
    prec = None
    for tf in tfs:
        val = tf_sat(tf, k1=k1)
        gain = "-" if prec is None else f"+{val - prec:.4f}"
        pct = (val / borne) * 100
        print(f"{tf:<6} {val:<12.4f} {gain:<12} {pct:.2f}%")
        prec = val
    print("Comparaison diapo 31 : on retrouve exactement les memes valeurs (1.00 a tf=1,")
    print("1.375 a tf=2, convergence vers 2.20 quand tf devient grand).")

    # --- A3 ---
    print("\n" + "=" * 65)
    print("PARTIE A - A3 : Courbes TF_sat en fonction de tf")
    print("=" * 65)
    tf_range = list(range(0, 31))
    k1_vals = [0.5, 1.2, 2.0, 10]
    couleurs = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]

    plt.figure(figsize=(8, 5))
    for val_k1, col in zip(k1_vals, couleurs):
        y = [tf_sat(tf, k1=val_k1) for tf in tf_range]
        plt.plot(tf_range, y, label=f"k1 = {val_k1}", color=col)
        plt.axhline(y=val_k1 + 1, color=col, linestyle="--", alpha=0.5, label=f"borne k1+1 = {val_k1 + 1}")

    plt.plot(tf_range, tf_range, label="TF brut (y = tf)", color="black", linewidth=1.8)
    plt.ylim(0, 13)
    plt.xlabel("tf")
    plt.ylabel("TF_sat")
    plt.title("Saturation de TF dans BM25 selon k1")
    plt.legend(loc="upper left", fontsize=8, ncol=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_path = os.path.join(os.path.dirname(__file__), "fig_partie_a_tf_sat.png")
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Graphique sauvegarde : {fig_path}")

    print("- Courbe la plus proche du modele booleen : k1 = 0.5 (sature tres vite des tf=1).")
    print("- Courbe la plus proche du TF brut : k1 = 10 (croissance quasi lineaire au debut).")
    print("- Verification quand k1 -> 0 (avec k1 = 0.01) :")
    for tf in [1, 5, 20, 50]:
        print(f"    tf={tf:<2} -> TF_sat = {tf_sat(tf, k1=0.01):.6f} (tend vers 1.0)")

    # --- A4 ---
    print("\n" + "=" * 65)
    print("PARTIE A - A4 : Point de demi-saturation et fraction p")
    print("=" * 65)
    print("Calcul : tf*(k1+1)/(tf+K_D) = p*(k1+1) => tf/(tf+K_D) = p => tf = K_D * p / (1 - p).")
    print("Pour p = 0.5 : tf = K_D * 0.5 / 0.5 = K_D.")
    for p in [0.5, 0.9]:
        tf_p = k1 * p / (1 - p)
        val_p = tf_sat(tf_p, k1=k1)
        print(f"  p = {p} : tf = {tf_p:.2f} -> TF_sat = {val_p:.4f} (ratio = {val_p / borne:.4f})")

    # --- A5 ---
    print("\n" + "=" * 65)
    print("PARTIE A - A5 : Effet de la longueur (|D|=50 vs |D|=200, avgdl=100, tf=3)")
    print("=" * 65)
    tf_court = tf_sat(3, k1=1.2, b=0.75, dl=50, avgdl=100)
    tf_long = tf_sat(3, k1=1.2, b=0.75, dl=200, avgdl=100)
    print(f"Document court (|D|=50)  : TF_sat = {tf_court:.4f} ({tf_court/borne*100:.1f}% de la borne)")
    print(f"Document long  (|D|=200) : TF_sat = {tf_long:.4f} ({tf_long/borne*100:.1f}% de la borne)")
    print("La saturation arrive plus vite dans le document court, ce qui est logique :")
    print("3 occurrences dans 50 mots representent une densite bien plus forte que dans 200 mots.")
