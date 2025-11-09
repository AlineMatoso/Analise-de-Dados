"""
Versão leve da análise completa de clustering
------------------------------------------------
- k-mer 2X2 com skip X (0..3)
- matriz binária presença/ausência
- PCA com até 300 componentes principais
- Teste rápido com KMeans, Agglomerative e GaussianMixture
- Métricas internas (Silhouette, Calinski, Davies-Bouldin) + externa (F1-score)
- Seleção da melhor configuração com baixo consumo de memória
"""

import re
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score, f1_score, confusion_matrix
from scipy.optimize import linear_sum_assignment
import warnings
warnings.filterwarnings('ignore')

# -------------------------
# CONFIGURAÇÕES GERAIS
# -------------------------
filename = 'astral-scopedom-seqres-gd-sel-gs-bib-95-2.08.fa.txt'
MAX_SEQ = 250         # processa até 250 sequências
MAX_SKIP = 3          # skip X em 0..3
MAX_KMERS = 2000      # máximo de k-mers (limite de memória)
PCA_COMPONENTS = 300
RANDOM_STATE = 42

print("🚀 Iniciando análise leve de clustering...")

# -------------------------
# 1. LEITURA DO BANCO
# -------------------------
try:
    with open(filename, 'r', encoding='utf-8') as f:
        content = f.read()
except FileNotFoundError:
    raise SystemExit(f"❌ Arquivo '{filename}' não encontrado.")

headers = re.findall(r'^>(.*)$', content, flags=re.MULTILINE)
seqs = re.findall(r'^[^>][A-Za-z]+(?:\n[A-Za-z]+)*', content, flags=re.MULTILINE)
sequences = [re.sub(r'\s+', '', s) for s in seqs]

if len(sequences) > MAX_SEQ:
    sequences = sequences[:MAX_SEQ]
    headers = headers[:MAX_SEQ]
    print(f"⚠️  Limitado para {MAX_SEQ} sequências.")

print(f"📊 {len(sequences)} sequências carregadas.")

def extract_label(h):
    m = re.search(r'([a-z]\.[0-9]+\.[0-9]+\.[0-9]+)', h)
    return m.group(1) if m else h.strip()

true_labels = [extract_label(h) for h in headers]
print(f"🏷️  {len(set(true_labels))} rótulos verdadeiros encontrados.")

# -------------------------
# 2. EXTRAÇÃO DOS K-MERS
# -------------------------
def extract_2x2_kmers(seq, max_skip=3):
    kmers = set()
    for skip in range(max_skip + 1):
        for i in range(0, len(seq) - (4 + skip) + 1):
            p1 = seq[i:i+2]
            p2 = seq[i+2+skip:i+4+skip]
            if len(p1) == 2 and len(p2) == 2:
                kmers.add(f"{p1}|{skip}|{p2}")
    return kmers

print("🔤 Extraindo k-mers 2X2...")
all_kmers = set()
for i, seq in enumerate(sequences):
    if i % 50 == 0:
        print(f"   Processando seq {i+1}/{len(sequences)}")
    all_kmers.update(extract_2x2_kmers(seq, MAX_SKIP))
    if len(all_kmers) >= MAX_KMERS:
        break
all_kmers = sorted(list(all_kmers))[:MAX_KMERS]
print(f"📚 Total de {len(all_kmers)} k-mers únicos.")

# -------------------------
# 3. MATRIZ BINÁRIA
# -------------------------
print("🧮 Construindo matriz binária...")
kmer_index = {k: i for i, k in enumerate(all_kmers)}
mat = np.zeros((len(sequences), len(all_kmers)), dtype=np.uint8)
for i, seq in enumerate(sequences):
    for k in extract_2x2_kmers(seq, MAX_SKIP):
        if k in kmer_index:
            mat[i, kmer_index[k]] = 1
print(f"📐 Matriz: {mat.shape[0]} × {mat.shape[1]}")

# -------------------------
# 4. PCA
# -------------------------
print("📈 Aplicando PCA...")
scaler = StandardScaler(with_mean=False)
mat_scaled = scaler.fit_transform(mat)
n_comp = min(PCA_COMPONENTS, mat_scaled.shape[0], mat_scaled.shape[1])
pca = PCA(n_components=n_comp, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(mat_scaled)
print(f"🔹 Variância explicada: {np.sum(pca.explained_variance_ratio_):.2%}")

# -------------------------
# 5. FUNÇÃO DE MAPEAMENTO PARA F1
# -------------------------
def best_map(true_labels, pred_labels):
    uniq_true = sorted(list(set(true_labels)))
    mapping = {lab: i for i, lab in enumerate(uniq_true)}
    y_true = np.array([mapping[l] for l in true_labels])
    cm = confusion_matrix(y_true, pred_labels)
    row_ind, col_ind = linear_sum_assignment(cm.max() - cm)
    map_dict = {c: r for r, c in zip(row_ind, col_ind)}
    mapped_pred = np.array([map_dict.get(p, -1) for p in pred_labels])
    f1 = f1_score(y_true, mapped_pred, average='macro', zero_division=0)
    return f1

# -------------------------
# 6. EXECUÇÃO DE CLUSTERING
# -------------------------
cluster_range = [len(set(true_labels))-1, len(set(true_labels)), len(set(true_labels))+1]
algorithms = {
    "KMeans": lambda k: KMeans(n_clusters=k, random_state=RANDOM_STATE).fit(X_pca).labels_,
    "Agglomerative": lambda k: AgglomerativeClustering(n_clusters=k).fit(X_pca).labels_,
    "GaussianMixture": lambda k: GaussianMixture(n_components=k, random_state=RANDOM_STATE).fit(X_pca).predict(X_pca)
}

results = []
print("🔄 Executando algoritmos de clustering (modo rápido)...")

for alg, func in algorithms.items():
    for k in cluster_range:
        try:
            labels = func(k)
            if len(set(labels)) < 2:
                continue
            sil = silhouette_score(X_pca, labels)
            cal = calinski_harabasz_score(X_pca, labels)
            db = davies_bouldin_score(X_pca, labels)
            f1 = best_map(true_labels, labels)
            results.append((alg, k, sil, cal, db, f1))
            print(f"✅ {alg} (k={k}) → Sil={sil:.3f}, F1={f1:.3f}")
        except Exception as e:
            print(f"⚠️ {alg} (k={k}) falhou: {e}")

# -------------------------
# 7. RESULTADOS
# -------------------------
df = pd.DataFrame(results, columns=["Algoritmo", "Clusters", "Silhouette", "Calinski", "DaviesBouldin", "F1"])
best = df.loc[df["F1"].idxmax()]
print("\n🏆 Melhor configuração:")
print(best)

df.to_csv("fast_clustering_results.csv", index=False)
print("\n💾 Resultados salvos em 'fast_clustering_results.csv'")
print("✅ Análise leve concluída com sucesso!")
