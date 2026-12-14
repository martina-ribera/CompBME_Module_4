# import required libraries and data
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram

# data stored into variables
expression = pd.read_csv('CompBME_Module_4/train_expression_log2TPM.csv', index_col=0)  # training TCGA expression data
metadata = pd.read_csv("CompBME_Module_4/train_metadata.csv", index_col=0)  # training metadata
hallmarks = pd.read_csv("CompBME_Module_4/hallmark_genes_core.csv") # one column per hallmark

# genes filtered based on hallmark and samples based on metadata
HALLMARK = "Tumor-Promoting Inflammation"   # column name(s) in hallmark_genes_core.csv
genes = hallmarks[HALLMARK].dropna()        # drop the NA values in hallmark column
X = expression[genes]                       # expression data for selected hallmark
metadata = metadata.loc[X.index]            # match metadata rows to expression rows using the sample ID

print(f"{X.shape[1]} genes, {X.shape[0]} samples") # print the number of genes and samples

# plot the top 10 most highly expressed genes across samples
top10 = X.mean().nlargest(10).index 
sns.boxplot(data=X[top10], fliersize=0.5)
plt.xlabel("Gene")
plt.ylabel("Expression (log2(TPM))")
plt.xticks(rotation=45)
plt.title("Top 10 most highly expressed genes")
plt.tight_layout()
plt.show()

# perform PCA
Z = StandardScaler().fit_transform(X) # z-score each gene before PCA
pca = PCA(n_components=10) # create PCA model based on selected number of principal components 
PCs = pd.DataFrame(pca.fit_transform(Z), index=X.index, columns=[f"PC{i+1}" for i in range(10)]) # get the PCA scores for each sample and store in a DataFrame
variance_explained = pca.explained_variance_ratio_ * 100   # % variance explained by each PCA

# bar plot of % variance explained by each PC
plt.bar(PCs.columns, variance_explained)
plt.xlabel("Principal component")
plt.ylabel("% variance explained")
plt.title("Variance explained by each PC")
plt.tight_layout()
plt.show()

# plot scatterplot of PCA results, colored by metadata category
# PC1 vs PC2
metadata_label = "cancer_type" # label by cancer_type
plt.figure(figsize=(8, 6))
sns.scatterplot(x=PCs["PC1"], y=PCs["PC2"], hue=metadata[metadata_label], s=12, palette="husl") # plotting PC1 vs. PC2
plt.xlabel(f"PC1 ({variance_explained[0]:.1f}%)")
plt.ylabel(f"PC2 ({variance_explained[1]:.1f}%)")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7, title=metadata_label)
plt.title("PCA colored by " + metadata_label)
plt.tight_layout()
plt.show()

# PC1 vs PC3
plt.figure(figsize=(8, 6))
sns.scatterplot(x=PCs["PC1"], y=PCs["PC3"], hue=metadata[metadata_label], s=12, palette="husl") # plotting PC1 vs. PC2
plt.xlabel(f"PC1 ({variance_explained[0]:.1f}%)")
plt.ylabel(f"PC3 ({variance_explained[2]:.1f}%)")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7, title=metadata_label)
plt.title("PCA colored by " + metadata_label)
plt.tight_layout()
plt.show()

# plot the top 5 positive and top 5 negative PC1 loadings
loadings = pd.Series(pca.components_[0], index=X.columns).sort_values()
pd.concat([loadings.head(5), loadings.tail(5)]).plot.barh()
plt.xlabel("PC1 loading")
plt.ylabel("Gene")
plt.title("Genes contributing most to PC1")
plt.tight_layout()
plt.show()

# plot the top 5 positive and top 5 negative PC2 loadings
loadings = pd.Series(pca.components_[1], index=X.columns).sort_values()
pd.concat([loadings.head(5), loadings.tail(5)]).plot.barh()
plt.xlabel("PC2 loading")
plt.ylabel("Gene")
plt.title("Genes contributing most to PC2")
plt.tight_layout()
plt.show()

# plot the top 5 positive and top 5 negative PC3 loadings
loadings = pd.Series(pca.components_[2], index=X.columns).sort_values()
pd.concat([loadings.head(5), loadings.tail(5)]).plot.barh()
plt.xlabel("PC3 loading")
plt.ylabel("Gene")
plt.title("Genes contributing most to PC3")
plt.tight_layout()
plt.show()

# silhouette plot to choose K
ks = range(2, 11)
inertia, sil = [], []
k_max = 0
K = 0
i = 0
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(PCs)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(PCs, km.labels_))
    
    # determines the point in which the silhouette score is the highest, which determines the number of clusters
    if sil[i] > k_max:
        k_max = sil[i]
        K = i + 2
    i += 1
    
# Silhouette plot
plt.plot(ks, sil, "o-")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Silhouette score")
plt.title("Silhouette plot")
plt.show()

# k mean clustering
kmeans = KMeans(n_clusters=K, n_init=10, random_state=0).fit(PCs)
km_labels = kmeans.labels_
centroids = kmeans.cluster_centers_[:, :2]   # PC1 and PC2 coordinates of each centroid, for plotting

# scatterplot colored by the k-means clusters
plot_df = PCs[["PC1", "PC2"]].assign(cluster=km_labels)
plt.figure(figsize=(8, 6))
sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="cluster", palette=sns.color_palette("tab10", K), s=18, alpha=0.7)
plt.scatter(centroids[:, 0], centroids[:, 1], marker="X", s=150, color="black", edgecolor="white", label="Centroid", zorder=3) # final centroids
plt.xlabel(f"PC1 ({variance_explained[0]:.1f}%)")
plt.ylabel(f"PC2 ({variance_explained[1]:.1f}%)")
plt.legend(title="Cluster")
plt.title(f"K-means clusters, K = {K}")
plt.tight_layout()
plt.show()

# plot fraction of cancer types in each cluster 
ct = pd.crosstab(km_labels, metadata[metadata_label], normalize="index")   # each row sums to 1
sns.heatmap(ct, vmin = 0, vmax = 1, cmap="viridis", cbar_kws={"label": "Fraction of cluster"})
plt.title("Fraction of Cancer Types in each Cluster")
plt.xlabel(metadata_label); plt.ylabel("Cluster")
plt.show()

# scatterplot colored by the k-means clusters
plot_df = PCs[["PC1", "PC3"]].assign(cluster=km_labels)
plt.figure(figsize=(8, 6))
sns.scatterplot(data=plot_df, x="PC1", y="PC3", hue="cluster", palette=sns.color_palette("tab10", K), s=18, alpha=0.7)
plt.scatter(centroids[:, 0], centroids[:, 1], marker="X", s=150, color="black", edgecolor="white", label="Centroid", zorder=3) # final centroids
plt.xlabel(f"PC1 ({variance_explained[0]:.1f}%)")
plt.ylabel(f"PC3 ({variance_explained[2]:.1f}%)")
plt.legend(title="Cluster")
plt.title(f"K-means clusters, K = {K}")
plt.tight_layout()
plt.show()

ct = pd.crosstab(km_labels, metadata[metadata_label], normalize="index")   # each row sums to 1
sns.heatmap(ct, vmin = 0, vmax = 1, cmap="viridis", cbar_kws={"label": "Fraction of cluster"})
plt.title("Fraction of Cancer Types in each Cluster")
plt.xlabel(metadata_label); plt.ylabel("Cluster")
plt.show()