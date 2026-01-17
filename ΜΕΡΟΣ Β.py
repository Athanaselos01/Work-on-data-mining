# ΜΕΡΟΣ Β - Συσταδοποίηση
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.neighbors import NearestNeighbors
from scipy.cluster.hierarchy import dendrogram, linkage

df = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")

def parse_bp(bp):
    try:
        s, d = map(int, str(bp).split('/'))
        return s, d
    except:
        return np.nan, np.nan

df[['Systolic', 'Diastolic']] = df['Blood Pressure'].apply(lambda x: pd.Series(parse_bp(x)))

features = ['Age','Sleep Duration','Quality of Sleep','Stress Level','Heart Rate','Daily Steps','Systolic','Diastolic']
X = df[features]

X_scaled = StandardScaler().fit_transform(X)

inertia = []
for k in range(1,11):
    inertia.append(KMeans(n_clusters=k, random_state=42).fit(X_scaled).inertia_)

plt.plot(range(1,11), inertia); plt.show()

df['KMeans_Cluster'] = KMeans(n_clusters=3, random_state=42).fit_predict(X_scaled)
print(df.groupby('KMeans_Cluster')[features].mean())

linked = linkage(X_scaled, method='ward')
dendrogram(linked); plt.show()

df['Agglomerative_Cluster'] = AgglomerativeClustering(n_clusters=3).fit_predict(X_scaled)
print(df.groupby('Agglomerative_Cluster')[features].mean())

distances = NearestNeighbors(n_neighbors=5).fit(X_scaled).kneighbors(X_scaled)[0]
plt.plot(np.sort(distances[:,4])); plt.show()

df['DBSCAN_Cluster'] = DBSCAN(eps=0.9, min_samples=5).fit_predict(X_scaled)
print(df['DBSCAN_Cluster'].value_counts())
