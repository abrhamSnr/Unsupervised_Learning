import streamlit as st
import math
import matplotlib.pyplot as plt 
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
import pandas as pd
import numpy as np
import seaborn as sns

X,y=make_blobs(n_samples=1000, centers=100, n_features=2)
scaler = StandardScaler()
normalized_data = scaler.fit_transform(X)
df = pd.DataFrame(normalized_data)

#Kmeans clustring
def k_means_clustring(df, k, learning_rate=10):
    df_copy = df.copy()
    first_sample_centroid = df_copy.sample(n=k)
    centroid_history = []
    centroid_history.append(first_sample_centroid.to_numpy())
    lable_history= []
    lable =[]
    for _ in range(learning_rate):
        for i in df_copy.to_numpy():
            distance_arr = []
            for j in centroid_history[len(centroid_history)-1]:
                distance = math.sqrt((i[0]-j[0]) ** 2 + (i[1]-j[1]) ** 2)
                distance_arr.append(distance)
            lable.append(distance_arr.index(min(distance_arr)))
            distance_arr = []
        df_copy['lable'] = lable
        lable_history.append(lable.copy())
        lable = []
        new_centroid = df_copy.groupby('lable').mean()
        centroid_history.append(new_centroid.to_numpy())
    centroid_history.pop()
    return centroid_history, lable_history

# ------------- STREAMLIT APP LAYOUT ---------------- #

st.set_page_config(page_title="K-Means Visualizer", layout="wide")

st.title("K-Means Clustering Visualizer")

st.markdown(
    "Use the controls on the left to change the dataset and K-Means "
    "parameters, then move the **Iteration** slider to see how the "
    "centroids move and clusters form."
)

# ----- Sidebar controls ----- #
st.sidebar.header("Settings")


n_clusters = st.sidebar.slider(
    "Number of clusters (k)", min_value=2, max_value=8, value=4, step=1
)


learning_rate = st.sidebar.number_input(
    "Learning Rate", min_value=0, max_value=100, value=10, step=1
)

# ----- Generate data ----- #
X,y=make_blobs(n_samples=1000, centers=100, n_features=2)
scaler = StandardScaler()
normalized_data = scaler.fit_transform(X)
df = pd.DataFrame(normalized_data)

st.write(f"Data shape: `{X.shape[0]} samples × {X.shape[1]} features`")

# ----- Run K-Means and record history ----- #
centroid_history, label_history = k_means_clustring(df, k=n_clusters, learning_rate=learning_rate)

# ----- Choose iteration to visualize ----- #
step = st.slider("Iteration", min_value=0, max_value=len(centroid_history) - 1, value=0)
current_centroids = centroid_history[step]
current_labels = label_history[step]

# ----- Plot ----- #
fig, ax = plt.subplots(figsize=(4, 4))
scatter = ax.scatter(df[0],df[1],c=current_labels)
ax.scatter(current_centroids[:, 0], current_centroids[:, 1], c='red', marker="X")
ax.set_title(f"K-Means – iteration {step}")
ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")
ax.grid(alpha=0.2)
st.pyplot(fig, use_container_width=False)

# ----- Info box ----- #
st.markdown("### Iteration details")
st.write(f"- Iteration: **{step}** out of **{len(centroid_history) - 1}**")
st.write(
    "Each step does:\n"
    "1. Assign each point to the nearest centroid (color).\n"
    "2. Move each centroid to the mean of its assigned points (X markers)."
)