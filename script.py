import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering, SpectralClustering, Birch
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score, f1_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from scipy.stats import mode
import re
import warnings
warnings.filterwarnings('ignore')

# ==================================================
# 1. CONFIGURAÇÃO
# ==================================================

print("🚀 Iniciando análise otimizada de clustering...")

N_KMERS = 300        # número máximo de k-mers
SKIP_RANGE = 3       # range para o X no padrão 2X2 (X = 1, 2, 3)
N_PCA_COMPONENTS = 50  # Reduzido para evitar overfitting
MAX_SEQUENCES = 300

# ==================================================
# 2. CARREGAR E PROCESSAR DADOS
# ==================================================

print("📁 Carregando dados...")

filename = 'astral-scopedom-seqres-gd-sel-gs-bib-95-2.08.fa.txt'

try:
    with open(filename, 'r') as f:
        content = f.read()
except FileNotFoundError:
    print(f"❌ ERRO: Arquivo '{filename}' não encontrado!")
    exit()

# Parse das sequências (limitando se necessário)
headers = re.findall(r'>.*?(?=\n[A-Z]|$)', content, re.DOTALL)
sequences = re.findall(r'>.*?\n([A-Za-z\n]+)', content, re.DOTALL)
sequences = [re.sub(r'\n', '', seq) for seq in sequences]

if len(sequences) > MAX_SEQUENCES:
    sequences = sequences[:MAX_SEQUENCES]
    headers = headers[:MAX_SEQUENCES]
    print(f"⚠️  Limitado para {MAX_SEQUENCES} sequências para processamento mais rápido")

print(f"📊 {len(sequences)} sequências carregadas")

# Extrair labels reais
def extract_scop_domain(header):
    match = re.search(r'([a-z]\.[0-9]+\.[0-9]+\.[0-9]+)', header)
    return match.group(1) if match else "unknown"

true_labels = [extract_scop_domain(h) for h in headers]
unique_domains = len(set(true_labels))
print(f"🏷️  {unique_domains} domínios SCOP identificados")

# Converter labels para numéricos para métricas
label_encoder = LabelEncoder()
true_labels_numeric = label_encoder.fit_transform(true_labels)

# Função para calcular F1-Score adaptado
def calculate_adapted_f1_score(true_domains, cluster_labels):
    """
    Calcula F1-Score adaptado para quando número de clusters ≠ número de classes verdadeiras
    """
    try:
        # Se temos poucas classes verdadeiras, usar weighted F1
        if len(set(true_domains)) < len(set(cluster_labels)):
            # Mapear cada cluster para a classe verdadeira mais frequente
            cluster_to_domain = {}
            for cluster in set(cluster_labels):
                mask = cluster_labels == cluster
                if sum(mask) > 0:
                    most_common = mode(true_domains[mask])[0]
                    cluster_to_domain[cluster] = most_common[0] if isinstance(most_common, np.ndarray) else most_common
            
            # Prever baseado no mapeamento
            predicted_domains = [cluster_to_domain.get(cluster, true_domains[0]) for cluster in cluster_labels]
            return f1_score(true_domains, predicted_domains, average='weighted')
        else:
            return f1_score(true_domains, cluster_labels, average='weighted')
    except:
        return np.nan

# ==================================================
# 3. GERAR MATRIZ DE KMERS 2X2
# ==================================================

print("🔬 Gerando matriz de características com k-mers 2X2...")

def generate_2x2_kmers(sequences, skip_range=3, max_kmers=300):
    """Gera lista de k-mers no formato 2X2 que realmente aparecem nas sequências"""
    all_kmers = set()
    
    # Primeiro: extrair k-mers reais das sequências
    for seq in sequences:
        for skip in range(1, skip_range + 1):  # X = 1, 2, 3
            for i in range(len(seq) - (2 + skip)):
                if i + skip + 1 < len(seq):
                    kmer = seq[i] + seq[i + skip + 1]  # Padrão 2X2: posição i e i+skip+1
                    all_kmers.add(kmer)
                if len(all_kmers) >= max_kmers:
                    return sorted(list(all_kmers))
    
    return sorted(list(all_kmers))

def extract_2x2_kmers_from_seq(seq, skip_range=3):
    """Extrai k-mers 2X2 de uma única sequência"""
    seq_kmers = set()
    for skip in range(1, skip_range + 1):
        for i in range(len(seq) - (2 + skip)):
            if i + skip + 1 < len(seq):
                kmer = seq[i] + seq[i + skip + 1]
                seq_kmers.add(kmer)
    return seq_kmers

# Extrai k-mers reais no formato 2X2
all_kmers = generate_2x2_kmers(sequences, skip_range=SKIP_RANGE, max_kmers=N_KMERS)
print(f"🔤 {len(all_kmers)} k-mers 2X2 extraídos")
print(f"   Exemplos: {list(all_kmers)[:10]}")

# Cria matriz binária de presença
matrix = []
for idx, seq in enumerate(sequences):
    if idx % 50 == 0:
        print(f"   Processando sequência {idx+1}/{len(sequences)}")
    seq_kmers = extract_2x2_kmers_from_seq(seq, skip_range=SKIP_RANGE)
    presence_vector = [1 if kmer in seq_kmers else 0 for kmer in all_kmers]
    matrix.append(presence_vector)

matrix = np.array(matrix)
print(f"📐 Matriz: {matrix.shape[0]} sequências × {matrix.shape[1]} características")

# ==================================================
# 4. PCA E NORMALIZAÇÃO
# ==================================================

print("🎯 Aplicando PCA...")

# Limpeza preventiva
matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)

# Escalonar
scaler = StandardScaler()
matrix_scaled = scaler.fit_transform(matrix)

# Verificar variância antes do PCA
var_mean = np.var(matrix_scaled, axis=0).mean()
print(f"🔍 Variância média antes do PCA: {var_mean:.6f}")

if var_mean == 0:
    print("❌ Dados sem variação suficiente — não é possível aplicar PCA.")
    exit()

# PCA com número reduzido de componentes
n_components = min(N_PCA_COMPONENTS, matrix_scaled.shape[0], matrix_scaled.shape[1])
pca = PCA(n_components=n_components)
pca_result = pca.fit_transform(matrix_scaled)
explained = np.nansum(pca.explained_variance_ratio_)
print(f"📊 Dados para clustering: {pca_result.shape}")
print(f"📈 Variância explicada total: {explained:.2%}")
print(f"📈 Variância explicada pelos primeiros 10 componentes: {np.sum(pca.explained_variance_ratio_[:10]):.2%}")

X = pca_result

# ==================================================
# 5. CLUSTERING COMPLETO COM F1-SCORE
# ==================================================

print("⚙️  Configurando algoritmos...")
cluster_range = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15]
print(f"🔢 Testando clusters: {cluster_range}")

results = []

print("🔄 Executando todos os algoritmos do scikit-learn...")

for n_clusters in cluster_range:
    print(f"\n🔹 Testando com {n_clusters} clusters:")
    
    # KMeans
    print(f"   📋 KMeans")
    try:
        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit(X)
        sil = silhouette_score(X, km.labels_)
        ch = calinski_harabasz_score(X, km.labels_)
        db = davies_bouldin_score(X, km.labels_)
        f1 = calculate_adapted_f1_score(true_labels_numeric, km.labels_)
        results.append(("KMeans", n_clusters, sil, ch, db, f1))
        print(f"      ✅ Silhouette: {sil:.4f}, F1-Score: {f1:.4f}")
    except Exception as e:
        print(f"      ❌ Falha: {e}")

    # Agglomerative Clustering
    print(f"   📋 Agglomerative")
    try:
        agg = AgglomerativeClustering(n_clusters=n_clusters).fit(X)
        sil = silhouette_score(X, agg.labels_)
        ch = calinski_harabasz_score(X, agg.labels_)
        db = davies_bouldin_score(X, agg.labels_)
        f1 = calculate_adapted_f1_score(true_labels_numeric, agg.labels_)
        results.append(("Agglomerative", n_clusters, sil, ch, db, f1))
        print(f"      ✅ Silhouette: {sil:.4f}, F1-Score: {f1:.4f}")
    except Exception as e:
        print(f"      ❌ Falha: {e}")

    # Gaussian Mixture
    print(f"   📋 GaussianMixture")
    try:
        gm = GaussianMixture(n_components=n_clusters, random_state=42).fit(X)
        labels = gm.predict(X)
        sil = silhouette_score(X, labels)
        ch = calinski_harabasz_score(X, labels)
        db = davies_bouldin_score(X, labels)
        f1 = calculate_adapted_f1_score(true_labels_numeric, labels)
        results.append(("GaussianMixture", n_clusters, sil, ch, db, f1))
        print(f"      ✅ Silhouette: {sil:.4f}, F1-Score: {f1:.4f}")
    except Exception as e:
        print(f"      ❌ Falha: {e}")

    # Spectral Clustering
    print(f"   📋 Spectral Clustering")
    try:
        spectral = SpectralClustering(n_clusters=n_clusters, random_state=42, n_init=10).fit(X)
        sil = silhouette_score(X, spectral.labels_)
        ch = calinski_harabasz_score(X, spectral.labels_)
        db = davies_bouldin_score(X, spectral.labels_)
        f1 = calculate_adapted_f1_score(true_labels_numeric, spectral.labels_)
        results.append(("Spectral", n_clusters, sil, ch, db, f1))
        print(f"      ✅ Silhouette: {sil:.4f}, F1-Score: {f1:.4f}")
    except Exception as e:
        print(f"      ❌ Falha: {e}")

    # BIRCH
    print(f"   📋 BIRCH")
    try:
        birch = Birch(n_clusters=n_clusters).fit(X)
        sil = silhouette_score(X, birch.labels_)
        ch = calinski_harabasz_score(X, birch.labels_)
        db = davies_bouldin_score(X, birch.labels_)
        f1 = calculate_adapted_f1_score(true_labels_numeric, birch.labels_)
        results.append(("BIRCH", n_clusters, sil, ch, db, f1))
        print(f"      ✅ Silhouette: {sil:.4f}, F1-Score: {f1:.4f}")
    except Exception as e:
        print(f"      ❌ Falha: {e}")

# DBSCAN (não usa número fixo de clusters)
print(f"\n🔹 DBSCAN (clusters automáticos):")
try:
    # Testar diferentes parâmetros para DBSCAN
    for eps in [0.3, 0.5, 0.7, 1.0]:
        for min_samples in [3, 5, 7]:
            dbscan = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
            unique_clusters = len(set(dbscan.labels_)) - (1 if -1 in dbscan.labels_ else 0)
            if unique_clusters > 1 and unique_clusters < len(X) // 2:
                sil = silhouette_score(X, dbscan.labels_)
                ch = calinski_harabasz_score(X, dbscan.labels_)
                db = davies_bouldin_score(X, dbscan.labels_)
                f1 = calculate_adapted_f1_score(true_labels_numeric, dbscan.labels_)
                results.append((f"DBSCAN(eps={eps}, min={min_samples})", unique_clusters, sil, ch, db, f1))
                print(f"      ✅ eps={eps}, min_samples={min_samples}: {unique_clusters} clusters, Silhouette: {sil:.4f}, F1-Score: {f1:.4f}")
                break
except Exception as e:
    print(f"      ❌ Falha: {e}")

# ==================================================
# 6. RESULTADOS DETALHADOS
# ==================================================

print("\n" + "="*100)
print("🎯 PAINEL COMPLETO DE RESULTADOS - CLUSTERING OTIMIZADO")
print("="*100)

if results:
    df = pd.DataFrame(results, columns=["Algoritmo", "Clusters", "Silhouette", "Calinski-Harabasz", "Davies-Bouldin", "F1-Score"])
    
    # Filtrar resultados válidos (Silhouette > 0)
    df_valid = df[df["Silhouette"] > -1]
    
    if len(df_valid) > 0:
        # Melhor por Silhouette (métrica interna)
        best_silhouette = df_valid.loc[df_valid["Silhouette"].idxmax()]
        
        # Melhor por F1-Score (métrica externa) - filtrar NaN
        df_f1_valid = df_valid[df_valid["F1-Score"].notna()]
        if len(df_f1_valid) > 0:
            best_f1 = df_f1_valid.loc[df_f1_valid["F1-Score"].idxmax()]
        else:
            best_f1 = None
        
        print("\n📊 Resultados Detalhados:")
        print(df_valid.round(4).sort_values("Silhouette", ascending=False))
        
        print("\n🏆 MELHOR CONFIGURAÇÃO POR SILHOUETTE (Métrica Interna):")
        print(f"   Algoritmo: {best_silhouette['Algoritmo']}")
        print(f"   Clusters: {best_silhouette['Clusters']}")
        print(f"   Silhouette Score: {best_silhouette['Silhouette']:.4f}")
        if not pd.isna(best_silhouette['F1-Score']):
            print(f"   F1-Score: {best_silhouette['F1-Score']:.4f}")
        
        if best_f1 is not None:
            print("\n🏆 MELHOR CONFIGURAÇÃO POR F1-SCORE (Métrica Externa):")
            print(f"   Algoritmo: {best_f1['Algoritmo']}")
            print(f"   Clusters: {best_f1['Clusters']}")
            print(f"   F1-Score: {best_f1['F1-Score']:.4f}")
            print(f"   Silhouette Score: {best_f1['Silhouette']:.4f}")
            
            # Correlação entre métricas (apenas se temos F1-Scores válidos)
            f1_correlation = df_valid['Silhouette'].corr(df_valid['F1-Score'])
            print(f"\n📈 Correlação entre Silhouette e F1-Score: {f1_correlation:.4f}")
        else:
            print("\n⚠️  Não foi possível calcular F1-Score para nenhum algoritmo")
        
        # Recomendação final baseada em ambas as métricas
        print("\n💡 RECOMENDAÇÃO FINAL:")
        if best_f1 is not None and best_f1['F1-Score'] > 0.6 and best_f1['Silhouette'] > 0.4:
            print(f"   ✅ Use {best_f1['Algoritmo']} com {best_f1['Clusters']} clusters (melhor F1-Score: {best_f1['F1-Score']:.4f})")
        elif best_silhouette['Silhouette'] > 0.5:
            print(f"   ✅ Use {best_silhouette['Algoritmo']} com {best_silhouette['Clusters']} clusters (melhor Silhouette: {best_silhouette['Silhouette']:.4f})")
        else:
            print(f"   🔍 Estrutura de clusters fraca. Melhor opção: {best_silhouette['Algoritmo']} com {best_silhouette['Clusters']} clusters")
            
        # Configurar para visualização
        best_algo = best_silhouette["Algoritmo"]
        best_clusters = int(best_silhouette["Clusters"])
        
    else:
        print("❌ Nenhum resultado válido com Silhouette > 0")
        print("💡 Os dados podem não ter estrutura de clusters clara")
        best_algo = None
        best_clusters = None
        
else:
    print("❌ Nenhum resultado válido obtido")
    print("💡 Possíveis causas:")
    print("   - Dados muito homogêneos")
    print("   - Parâmetros muito restritivos")
    best_algo = None
    best_clusters = None

print("="*100)
print("✅ Execução concluída!")

# ==================================================
# 7. VISUALIZAÇÃO (Gráfico dos Clusters)
# ==================================================

import matplotlib.pyplot as plt

if best_algo is not None:
    print("📊 Gerando visualização 2D dos clusters...")

    # Recalcular o melhor modelo para visualização
    if "KMeans" in best_algo:
        model = KMeans(n_clusters=best_clusters, random_state=42, n_init=10).fit(X)
        labels = model.labels_
    elif "Agglomerative" in best_algo:
        model = AgglomerativeClustering(n_clusters=best_clusters).fit(X)
        labels = model.labels_
    elif "GaussianMixture" in best_algo:
        model = GaussianMixture(n_components=best_clusters, random_state=42).fit(X)
        labels = model.predict(X)
    elif "Spectral" in best_algo:
        model = SpectralClustering(n_clusters=best_clusters, random_state=42, n_init=10).fit(X)
        labels = model.labels_
    elif "BIRCH" in best_algo:
        model = Birch(n_clusters=best_clusters).fit(X)
        labels = model.labels_
    elif "DBSCAN" in best_algo:
        # Extrair parâmetros do DBSCAN
        eps = float(best_algo.split("eps=")[1].split(",")[0])
        min_samples = int(best_algo.split("min=")[1].split(")")[0])
        model = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
        labels = model.labels_
    else:
        labels = np.zeros(len(X))

    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(
        X[:, 0], X[:, 1],
        c=labels,
        cmap="tab10",
        s=60,
        alpha=0.8,
        edgecolor="k"
    )

    f1_display = best_silhouette['F1-Score'] if not pd.isna(best_silhouette['F1-Score']) else "N/A"
    plt.title(f"Clusters - {best_algo} ({len(set(labels))} grupos)\nSilhouette: {best_silhouette['Silhouette']:.4f}, F1-Score: {f1_display}", fontsize=14)
    plt.xlabel("Componente Principal 1")
    plt.ylabel("Componente Principal 2")
    plt.colorbar(scatter, label='Cluster')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Gráfico de variância explicada pelo PCA
    plt.figure(figsize=(10, 6))
    plt.plot(np.cumsum(pca.explained_variance_ratio_[:20]), 'b-', linewidth=2)
    plt.xlabel('Número de Componentes Principais')
    plt.ylabel('Variância Explicada Cumulativa')
    plt.title('Variância Explicada pelo PCA (Primeiros 20 Componentes)')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0.95, color='r', linestyle='--', alpha=0.7, label='95% de variância')
    plt.legend()
    plt.tight_layout()
    plt.show()

else:
    print("❌ Não foi possível gerar visualização - nenhum cluster válido encontrado")