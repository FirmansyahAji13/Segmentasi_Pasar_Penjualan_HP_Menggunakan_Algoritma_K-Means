import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import io

# Header
st.set_page_config(page_title="Segmentasi Pasar Toko HP", layout="wide")

# Judul Website
st.title("Website Segmentasi Pasar Toko HP")
st.markdown("""
Website ini membantu memetakan profil pelanggan berdasarkan daya beli mereka.
""")
st.markdown("---")

# Load Data
@st.cache_data
def load_data(uploaded_file):
    try:
        df = pd.read_csv(uploaded_file)
    except:
        uploaded_file.seek(0)
        stringio = io.StringIO(uploaded_file.getvalue().decode("utf-8"))
        processed_lines = []
        for line in stringio:
            line = line.strip()
            if not line: continue
            if line.startswith('"') and line.endswith('"'):
                content = line[1:-1].replace('""', '"')
                processed_lines.append(content)
            else:
                processed_lines.append(line)
        csv_content = "\n".join(processed_lines)
        df = pd.read_csv(io.StringIO(csv_content))
    
    df['Harga'] = pd.to_numeric(df['Harga'], errors='coerce')
    df = df.dropna(subset=['Harga'])
    return df

#Sidebar
with st.sidebar:
    st.header("1. Upload Data")
    uploaded_file = st.file_uploader("Upload file CSV", type=["csv"])
    
    st.divider()
    st.header("2. Konfigurasi Cluster")
    
    n_clusters = st.slider("Jumlah Segmen Pasar (K)", min_value=2, max_value=5, value=3)
    
    st.markdown("---")
    st.markdown("**Interpretasi Pilihan K:**")
    
    if n_clusters == 2:
        st.info("**2 Cluster:**\nPemisahan Sederhana.\n* **Low-End** (Murah)\n* **High-End** (Mahal)")
        cluster_names_map = ['Budget (Hemat)', 'Premium (Mahal)']
    elif n_clusters == 3:
        st.success("**3 Cluster (Rekomendasi):**\n* **Entry Level** (Murah)\n* **Mid-Range** (Menengah)\n* **Flagship** (Sultan)")
        cluster_names_map = ['Entry Level', 'Mid-Range', 'Flagship']
    elif n_clusters == 4:
        st.warning("**4 Cluster:**\nDetail pada segmen menengah.\n* **Entry**\n* **Lower-Mid**\n* **Upper-Mid**\n* **Flagship**")
        cluster_names_map = ['Entry Level', 'Lower-Mid', 'Upper-Mid', 'Flagship']
    else: # 5 Cluster
        st.error("**5 Cluster:**\nSangat Detail.\n* **Entry**\n* **Budget**\n* **Mid**\n* **High**\n* **Ultra**")
        cluster_names_map = ['Tier 1 (Murah)', 'Tier 2', 'Tier 3', 'Tier 4', 'Tier 5 (Mahal)']

#MAIN PAGE
if uploaded_file is not None:
    # Load Data
    df = load_data(uploaded_file)
    
    # Modeling
    X = df[['Harga']].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    df['Cluster'] = kmeans.labels_
    
    # Penamaan Cluster Otomatis
    cluster_means = df.groupby('Cluster')['Harga'].mean().sort_values()
    
    # Mapping label lama
    mapping_sorted = {old_lbl: new_lbl for new_lbl, old_lbl in enumerate(cluster_means.index)}
    df['Sorted_Cluster'] = df['Cluster'].map(mapping_sorted)
    
    # Mapping ke Nama String (Budget, Mid, dll) sesuai pilihan K di sidebar
    final_name_map = {i: name for i, name in enumerate(cluster_names_map)}
    df['Kategori'] = df['Sorted_Cluster'].map(final_name_map)

    # Tampilan Hasil
    st.subheader(f"Hasil Analisis: {n_clusters} Segmen Pasar")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.write("**Statistik Harga**")
        # Tabel Statistik
        stats = df.groupby('Kategori')['Harga'].agg(['min', 'max', 'mean', 'count']).sort_values('mean')
        st.dataframe(stats.style.format("{:,.0f}"))
        
        # Silhouette Score
        score = silhouette_score(X_scaled, kmeans.labels_)
        st.metric("**Silhouette Score (Kualitas Data):**", f"{score:.4f}")
        
        # Penjelasan Score
        if score > 0.7:
            st.success("Cluster terpisah sangat sempurna.")
        elif score > 0.5:
            st.warning("Cluster terpisah cukup baik.")
        else:
            st.error("Cluster saling tumpang tindih.")

    with col2:
        st.write("**Visualisasi Sebaran Pelanggan**")
        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = sns.color_palette("viridis", n_clusters)
        
        sns.scatterplot(
            data=df, 
            x=df.index, 
            y='Harga', 
            hue='Kategori', 
            palette=colors,
            s=60, 
            ax=ax
        )
        ax.set_title(f'Sebaran Transaksi ({n_clusters} Cluster)')
        ax.set_xlabel('Urutan Transaksi')
        ax.set_ylabel('Harga (Rupiah)')
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

    # Data Table
    with st.expander("Lihat Detail Data Hasil Clustering"):
        st.dataframe(df[['no', 'tanggal', 'merk', 'type', 'Harga', 'nama pembeli', 'Kategori']])

else:
    st.info("Silahkan upload file CSV 'Data Penjualan Toko HP' di panel sebelah kiri untuk memulai analisis.")