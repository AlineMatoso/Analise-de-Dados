# complete_analysis.py
"""
Análise completa conforme requisitos:
- kmer 2X2 com skip X (pares de aminoácidos separados por X)
- matriz binária de presença/ausência para todas as combinações observadas
- PCA com 300 componentes principais
- Teste exaustivo de algoritmos do scikit-learn com variação de parâmetros
- Métricas internas + comparação com métrica externa (F1-score)
- Sugestão da melhor configuração
- Visualizações (PCA 2D + matriz de confusão)
"""

import re
import sys
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import (
    KMeans, MiniBatchKMeans, AgglomerativeClustering, DBSCAN,
    Birch, SpectralClustering, AffinityPropagation, MeanShift
)
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
    f1_score, confusion_matrix
)
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ------------------------------
# CONFIGURAÇÕES (ajustáveis)
# ------------------------------
print("🚀 Iniciando análise completa do banco...")

filename = 'astral-scopedom-seqres-gd-sel-gs-bib-95-2.08.fa.txt'  # ajuste se necessário
MAX_SEQ = 300                 # limite para processamento (ajustar conforme memória)
KMER_PAIR_SIZE = 2            # pares de aminoácidos (sempre 2 neste requisito)
MAX_SKIP = 3                  # consideraremos skips X = 0..MAX_SKIP (você pode aumentar)
MAX_KMERS = 5000              # limite superior de k-mers observados a considerar (memória)
PCA_N_COMPONENTS = 300        # requisito do trabalho
RANDOM_STATE = 42

# ------------------------------
# 1) CARREGAR DADOS
# ------------------------------
print("📁 Carregando dados...")

try:
    with open(filename, 'r', encoding='utf-8') as f:
        content = f.read()
except FileNotFoundError:
    print(f"❌ Arquivo {filename} não encontrado. Pare e verifique o nome/path.")
    sys.exit(1)

# lê cabeçalhos e sequências simples (assume FASTA-like)
headers = re.findall(r'^>(.*)$', content, flags=re.MULTILINE)
seqs = re.findall(r'^[^>][A-Za-z]+(?:\n[A-Za-z]+)*', content, flags=re.MULTILINE)
# normalize sequences (remove newlines/spaces)
sequences = [re.sub(r'\s+', '', s) for s in seqs]

if len(sequences) == 0:
    print("❌ Nenhuma sequência encontrada no arquivo.")
    sys.exit(1)

if len(sequences) > MAX_SEQ:
    sequences = sequences[:MAX_SEQ]
    headers = headers[:MAX_SEQ]
    print(f"⚠️  Limitado para {MAX_SEQ} sequências para processamento mais rápido")

print(f"📊 {len(sequences)} sequências carregadas.")

# extração de rótulos verdadeiros (ajustar regex conforme formato do header)
def extract_label_from_header(h):
    # tenta extrair formato 'a.1.1.1' se existir; senão, usa o header completo
    m = re.search(r'([a-z]\.[0-9]+\.[0-9]+\.[0-9]+)', h)
    return m.group(1) if m else h.strip()

true_labels = [extract_label_from_header(h) if idx < len(headers) else "unknown"
               for idx, h in enumerate(headers)]
unique_true_labels = sorted(list(set(true_labels)))
print(f"🏷️  {len(unique_true_labels)} domínios/labels verdadeiros identificados.")

# ------------------------------
# 2) EXTRAÇÃO 2X2 kmers (2 pairs, skip X), janela móvel
# ------------------------------
print("🔬 Extraindo k-mers 2X2 (pares com skip X) e montando dicionário de combinações...")

def extract_2x2_kmers_from_seq(seq, max_skip=3):
    """
    Retorna um set de strings representando kmers 2X2 (4 aminoácidos)
    com skip X variando de 0..max_skip. Padrão de construção:
      pair1 = seq[i:i+2]
      pair2 = seq[i+2+skip : i+4+skip]
    A janela percorre i de 0 até len(seq) - (4 + skip)
    """
    kmers = set()
    n = len(seq)
    for skip in range(0, max_skip + 1):
        length_needed = 4 + skip  # 2 + skip + 2
        for i in range(0, n - length_needed + 1):
            p1 = seq[i:i+2]
            p2 = seq[i+2+skip : i+4+skip]
            if len(p1) == 2 and len(p2) == 2:
                kmers.add(f"{p1}|{skip}|{p2}")  # inclui skip no token para distinção
    return kmers

# coletar todos os kmers observados no banco (até MAX_KMERS)
all_kmers_set = set()
for idx, seq in enumerate(sequences):
    if idx % 50 == 0:
        print(f"   Processando sequência {idx+1}/{len(sequences)} para extrair kmers")
    seq_kmers = extract_2x2_kmers_from_seq(seq, max_skip=MAX_SKIP)
    all_kmers_set.update(seq_kmers)
    if len(all_kmers_set) >= MAX_KMERS:
        break

all_kmers = sorted(list(all_kmers_set))[:MAX_KMERS]
print(f"🔤 {len(all_kmers)} k-mers 2X2 observados (com skip 0..{MAX_SKIP}).")

# ------------------------------
# 3) MONTAR A MATRIZ BINÁRIA (presence/absence)
# ------------------------------
print("🧮 Montando matriz binária (presença/ausência) ...")
matrix = np.zeros((len(sequences), len(all_kmers)), dtype=np.uint8)

kmer_index = {k: i for i, k in enumerate(all_kmers)}

for i, seq in enumerate(sequences):
    seq_kmers = extract_2x2_kmers_from_seq(seq, max_skip=MAX_SKIP)
    for k in seq_kmers:
        if k in kmer_index:  # apenas os kmers que estão na lista global
            matrix[i, kmer_index[k]] = 1

print(f"📐 Matriz: {matrix.shape[0]} sequências × {matrix.shape[1]} features")

# checagens básicas
nan_count = np.isnan(matrix).sum()
if nan_count > 0:
    print(f"⚠️ Encontrados {nan_count} NaNs; substituindo por 0.")
    matrix = np.nan_to_num(matrix, nan=0)

# ------------------------------
# 4) PCA (300 componentes principais)
# ------------------------------
print("📈 Projetando matriz em PCA (300 componentes principais, se possível)...")

# normalizar antes de PCA (StandardScaler)
scaler = StandardScaler(with_mean=False)  # dados binários; keep sparse-friendly approach
matrix_scaled = scaler.fit_transform(matrix)

# verificar variância
var_mean = np.var(matrix_scaled, axis=0).mean()
print(f"🔍 Variância média por feature (após escalonamento): {var_mean:.6f}")
if var_mean == 0:
    print("❌ Variância zero em todas as features — verifique extração de kmers.")
    sys.exit(1)

n_components = min(PCA_N_COMPONENTS, matrix_scaled.shape[1], matrix_scaled.shape[0])
print(f"ℹ️ PCA com n_components = {n_components}")
pca = PCA(n_components=n_components, svd_solver='auto', random_state=RANDOM_STATE)
X_pca = pca.fit_transform(matrix_scaled)
explained = np.nansum(pca.explained_variance_ratio_)
print(f"📊 Dados para clustering: {X_pca.shape}")
print(f"📈 Variância explicada por {n_components} componentes: {explained:.2%}")

# ------------------------------
# 5) DEFINIÇÃO DOS ALGORITMOS E GRADE DE PARÂMETROS
# ------------------------------
print("⚙️ Preparando algoritmos e grades de parâmetros para exploração...")

# número de clusters para testar (baseado no número de labels verdadeiros)
base_k = max(2, len(unique_true_labels))
cluster_range = list(range(max(2, base_k - 2), base_k + 4))  # por exemplo, ±2 em torno do verdadeiro

# grades simples (não exaustivas mas abrangentes)
param_grid = []

# KMeans
for k in cluster_range:
    param_grid.append(("KMeans", {"n_clusters": k}))

# MiniBatchKMeans
for k in cluster_range:
    param_grid.append(("MiniBatchKMeans", {"n_clusters": k, "batch_size": 64}))

# Agglomerative
for k in cluster_range:
    param_grid.append(("Agglomerative", {"n_clusters": k}))

# Birch
for k in cluster_range:
    param_grid.append(("Birch", {"n_clusters": k}))

# SpectralClustering (apenas para k até 10 por custo)
for k in [k for k in cluster_range if k <= 10]:
    param_grid.append(("SpectralClustering", {"n_clusters": k}))

# GaussianMixture
for k in cluster_range:
    param_grid.append(("GaussianMixture", {"n_components": k}))

# DBSCAN: variação de eps e min_samples
for eps in [0.3, 0.5, 0.7]:
    for ms in [3, 5]:
        param_grid.append(("DBSCAN", {"eps": eps, "min_samples": ms}))

# MeanShift & AffinityPropagation (parâmetros padrão - custo alto)
param_grid.append(("MeanShift", {}))
param_grid.append(("AffinityPropagation", {}))

print(f"🔢 Total de configurações a testar: {len(param_grid)}")

# ------------------------------
# 6) UTILS: MAPEAMENTO DE LABELS DE CLUSTER -> LABEL VERDADEIRO (Hungarian)
# ------------------------------
def best_map_clusters_to_labels(true_labels_list, pred_labels):
    """
    Dados rótulos verdadeiros (strings) e labels preditos (integers),
    retorna labels mapeados (integers) tentando maximizar correspondência e a F1 (macro).
    """
    # transform true labels to integers
    unique_true = sorted(list(set(true_labels_list)))
    true_to_int = {lab: idx for idx, lab in enumerate(unique_true)}
    y_true = np.array([true_to_int[l] for l in true_labels_list])

    # contingency matrix
    cont = confusion_matrix(y_true, pred_labels)
    # hungarian to maximize assignment -> minimize -cont
    row_ind, col_ind = linear_sum_assignment(cont.max() - cont)
    # create mapping from pred_label->true_int
    mapping = {}
    for r, c in zip(row_ind, col_ind):
        mapping[c] = r

    mapped_pred = np.full_like(pred_labels, fill_value=-1)
    for i, pl in enumerate(pred_labels):
        mapped_pred[i] = mapping.get(pl, -1)  # -1 se não mapeado

    # compute F1 (macro) ignoring unmapped clusters (-1)
    valid_idx = mapped_pred != -1
    if valid_idx.sum() == 0:
        return mapped_pred, 0.0
    f1_macro = f1_score(y_true[valid_idx], mapped_pred[valid_idx], average='macro')
    return mapped_pred, f1_macro

# ------------------------------
# 7) EXECUÇÃO DOS TESTES (rodar algoritmos, coletar métricas)
# ------------------------------
print("🔄 Executando algoritmos e coletando métricas...")

results = []
for idx, (alg_name, params) in enumerate(param_grid, 1):
    try:
        if alg_name == "KMeans":
            model = KMeans(n_clusters=params["n_clusters"], random_state=RANDOM_STATE).fit(X_pca)
            labels = model.labels_
        elif alg_name == "MiniBatchKMeans":
            model = MiniBatchKMeans(n_clusters=params["n_clusters"], batch_size=params["batch_size"],
                                    random_state=RANDOM_STATE).fit(X_pca)
            labels = model.labels_
        elif alg_name == "Agglomerative":
            model = AgglomerativeClustering(n_clusters=params["n_clusters"]).fit(X_pca)
            labels = model.labels_
        elif alg_name == "Birch":
            model = Birch(n_clusters=params["n_clusters"]).fit(X_pca)
            labels = model.labels_
        elif alg_name == "SpectralClustering":
            model = SpectralClustering(n_clusters=params["n_clusters"], random_state=RANDOM_STATE, assign_labels='kmeans').fit(X_pca)
            labels = model.labels_
        elif alg_name == "GaussianMixture":
            gm = GaussianMixture(n_components=params["n_components"], random_state=RANDOM_STATE).fit(X_pca)
            labels = gm.predict(X_pca)
        elif alg_name == "DBSCAN":
            db = DBSCAN(eps=params["eps"], min_samples=params["min_samples"]).fit(X_pca)
            labels = db.labels_
        elif alg_name == "MeanShift":
            ms = MeanShift().fit(X_pca)
            labels = ms.labels_
        elif alg_name == "AffinityPropagation":
            af = AffinityPropagation(random_state=RANDOM_STATE).fit(X_pca)
            labels = af.labels_
        else:
            print(f"⚠️ Algoritmo {alg_name} não implementado no loop; pulando.")
            continue

        # sanity: need at least 2 clusters for internal metrics
        unique_pred_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        if unique_pred_clusters < 2:
            # store result with NaNs but compute external mapping F1 as best effort
            mapped_pred, f1 = best_map_clusters_to_labels(true_labels, labels)
            results.append({
                "alg": alg_name,
                "params": params,
                "n_clusters": unique_pred_clusters,
                "silhouette": np.nan,
                "calinski": np.nan,
                "db": np.nan,
                "f1": f1
            })
            print(f"   [{idx}/{len(param_grid)}] {alg_name} {params} -> único cluster ou ruído (clusters={unique_pred_clusters})")
            continue

        # internal metrics (note: silhouette requires at least 2 clusters and < n_samples)
        sil = silhouette_score(X_pca, labels) if unique_pred_clusters >= 2 else np.nan
        cal = calinski_harabasz_score(X_pca, labels) if unique_pred_clusters >= 2 else np.nan
        dbs = davies_bouldin_score(X_pca, labels) if unique_pred_clusters >= 2 else np.nan

        # external metric F1 (map clusters to true labels)
        mapped_pred, f1 = best_map_clusters_to_labels(true_labels, labels)

        results.append({
            "alg": alg_name,
            "params": params,
            "n_clusters": unique_pred_clusters,
            "silhouette": float(sil) if not np.isnan(sil) else np.nan,
            "calinski": float(cal) if not np.isnan(cal) else np.nan,
            "db": float(dbs) if not np.isnan(dbs) else np.nan,
            "f1": float(f1)
        })

        print(f"   [{idx}/{len(param_grid)}] {alg_name} {params} -> clusters={unique_pred_clusters}, sil={sil:.4f}, f1={f1:.4f}")

    except Exception as e:
        print(f"   [{idx}/{len(param_grid)}] {alg_name} {params} -> Erro: {e}")
        results.append({
            "alg": alg_name,
            "params": params,
            "n_clusters": np.nan,
            "silhouette": np.nan,
            "calinski": np.nan,
            "db": np.nan,
            "f1": np.nan,
            "error": str(e)
        })
        continue

# ------------------------------
# 8) ANÁLISE DOS RESULTADOS E CORRELAÇÃO
# ------------------------------
print("\n" + "="*80)
print("🎯 RESUMO DOS TESTES DE CLUSTERING")
print("="*80)

df_results = pd.DataFrame(results)
# ordenar por f1 (decrescente) e mostrar colunas essenciais
df_display = df_results.sort_values(by='f1', ascending=False).reset_index(drop=True)
pd.set_option('display.max_colwidth', 120)
print(df_display[['alg', 'params', 'n_clusters', 'silhouette', 'calinski', 'db', 'f1']].head(20))

# correlações (entre métricas internas e F1)
# remover linhas com NaN nos pares considerados
corrs = {}
for internal in ['silhouette', 'calinski', 'db']:
    mask = df_results[internal].notna() & df_results['f1'].notna()
    if mask.sum() >= 2:
        rho, pval = spearmanr(df_results.loc[mask, internal], df_results.loc[mask, 'f1'])
        corrs[internal] = (rho, pval)
    else:
        corrs[internal] = (np.nan, np.nan)

print("\n🔗 Correlações (Spearman) entre métricas internas e F1:")
for k, (rho, pval) in corrs.items():
    print(f"   {k}: rho={rho:.4f} (p={pval:.4g})")

# ------------------------------
# 9) SUGESTÃO DA MELHOR CONFIGURAÇÃO
# ------------------------------
# 1) Melhor por F1
best_by_f1 = df_display.iloc[0]
# 2) Melhor por Silhouette (quando disponível)
valid_sil = df_results[df_results['silhouette'].notna()].sort_values(by='silhouette', ascending=False)
best_by_sil = valid_sil.iloc[0] if not valid_sil.empty else None

print("\n" + "-"*40)
print("🏆 Sugestões de melhores configurações:")
print("Melhor configuração por F1:")
print(best_by_f1[['alg', 'params', 'n_clusters', 'f1', 'silhouette']])
if best_by_sil is not None:
    print("\nMelhor configuração por Silhouette:")
    print(best_by_sil[['alg', 'params', 'n_clusters', 'silhouette', 'f1']])
else:
    print("Sem configuração válida de Silhouette para sugerir.")

# ------------------------------
# 10) VISUALIZAÇÃO DO MELHOR MODELO (PCA 2D)
# ------------------------------
print("\n📊 Gerando visualização 2D do melhor modelo (PCA PC1 x PC2)...")
best_row = best_by_f1
alg_name = best_row['alg']
params = best_row['params']
# re-treinar o modelo para obter labels (seguindo mesma lógica do loop)
def retrain_and_get_labels(alg_name, params, X):
    if alg_name == "KMeans":
        return KMeans(n_clusters=params["n_clusters"], random_state=RANDOM_STATE).fit_predict(X)
    if alg_name == "MiniBatchKMeans":
        return MiniBatchKMeans(n_clusters=params["n_clusters"], batch_size=params.get("batch_size",64),
                               random_state=RANDOM_STATE).fit_predict(X)
    if alg_name == "Agglomerative":
        return AgglomerativeClustering(n_clusters=params["n_clusters"]).fit_predict(X)
    if alg_name == "Birch":
        return Birch(n_clusters=params["n_clusters"]).fit_predict(X)
    if alg_name == "SpectralClustering":
        return SpectralClustering(n_clusters=params["n_clusters"], random_state=RANDOM_STATE,
                                  assign_labels='kmeans').fit_predict(X)
    if alg_name == "GaussianMixture":
        return GaussianMixture(n_components=params["n_components"], random_state=RANDOM_STATE).fit_predict(X)
    if alg_name == "DBSCAN":
        return DBSCAN(eps=params["eps"], min_samples=params["min_samples"]).fit_predict(X)
    if alg_name == "MeanShift":
        return MeanShift().fit_predict(X)
    if alg_name == "AffinityPropagation":
        return AffinityPropagation(random_state=RANDOM_STATE).fit_predict(X)
    return None

labels_best = retrain_and_get_labels(alg_name, params, X_pca)
# PCA 2D: usar as duas primeiras componentes (existem se n_components >= 2)
if X_pca.shape[1] < 2:
    print("⚠️ Não há 2 componentes PCA para plotar.")
else:
    plt.figure(figsize=(10,7))
    scatter = plt.scatter(X_pca[:,0], X_pca[:,1], c=labels_best, s=50, cmap='tab10', alpha=0.8, edgecolor='k')
    plt.title(f"Clusters pelo melhor modelo: {alg_name} {params} (F1={best_by_f1['f1']:.3f})")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend(*scatter.legend_elements(), title="Cluster", bbox_to_anchor=(1.05,1), loc='upper left')
    plt.tight_layout()
    plt.show()

# ------------------------------
# 11) MATRIZ DE CONFUSÃO (labels verdadeiros x clusters mapeados)
# ------------------------------
print("\n📈 Matriz de confusão entre rótulos verdadeiros e clusters mapeados (melhor por F1).")
mapped_pred, f1_val = best_map_clusters_to_labels(true_labels, labels_best)
# converter true labels para ints
unique_true = sorted(list(set(true_labels)))
true_to_int = {lab: idx for idx, lab in enumerate(unique_true)}
y_true_int = np.array([true_to_int[l] for l in true_labels])

cm = confusion_matrix(y_true_int, mapped_pred, labels=range(len(unique_true)))  # pode conter -1 colunas ignoradas
cm_df = pd.DataFrame(cm, index=unique_true, columns=[f"cluster_{i}" for i in range(cm.shape[1])])
print(cm_df)

# ------------------------------
# 12) SALVAR RESULTADOS EM CSV
# ------------------------------
out_df = df_results.copy()
out_df.to_csv("clustering_search_results.csv", index=False)
print("\n💾 Resultados salvos em 'clustering_search_results.csv'")

print("\n✅ Análise completa concluída!")
