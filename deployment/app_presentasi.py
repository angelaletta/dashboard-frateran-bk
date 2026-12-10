# ============================================================
# DASHBOARD PENGELOMPOKAN PROFIL SISWA
# SMA KATOLIK FRATERAN SURABAYA
# ============================================================

import streamlit as st
import pandas as pd
import io
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
from sklearn.manifold import TSNE          # untuk visualisasi 2‑D
from sklearn.metrics import silhouette_samples, silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


# ============================================================
# 1. KONFIGURASI HALAMAN
# ============================================================

st.set_page_config(
    page_title="Dashboard Pengelompokan Profil Siswa",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. CSS
# Hanya styling, tidak digunakan untuk membuat isi card
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #f5f7fb;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    section[data-testid="stSidebar"] [data-testid="stImage"] {
        display: flex;
        justify-content: center;
    }

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        text-align: center;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(
            180deg,
            #14243f 0%,
            #203d67 100%
        );
    }

    section[data-testid="stSidebar"] * {
        color: white;
    }

    section[data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.15);
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #e4e9f1;
        padding: 18px;
        border-radius: 12px;
        box-shadow: 0section[data-testid="stSidebar"] [data-testid="stImage"] {
                display: flex;
                justify-content: center;
            }
        
            section[data-testid="stSidebar"] h1,
            section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
                text-align: center;
            } 2px 8px rgba(15,23,42,0.04);
    }

    div[data-testid="stMetricLabel"] {
        color: #6b7280;
    }

    div[data-testid="stMetricValue"] {
        color: #17233c;
        font-weight: 700;
    }

    div[data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
    }

    h1, h2, h3 {
        color: #17233c;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 3. PATH PROJECT
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = BASE_DIR / "output"

MODELING_DIR = OUTPUT_DIR / "modeling"

TRANSFORMATION_DIR = OUTPUT_DIR / "data_transformation"

EVALUATION_DIR = OUTPUT_DIR / "evaluation"

ASSET_DIR = BASE_DIR / "assets"

PATH_LOGO = ASSET_DIR / "logo_frateran.png"

PATH_DATA = TRANSFORMATION_DIR / "5_data_transformation.csv"

PATH_SCALED = TRANSFORMATION_DIR / "5_data_scaled.csv"

PATH_LABEL = MODELING_DIR / "10_label_cluster_internal.csv"

PATH_MODEL_TERPILIH = EVALUATION_DIR / "05_model_terpilih.csv"

PATH_EVALUATION = EVALUATION_DIR / "01_hasil_evaluasi_model_final.csv"


# ============================================================
# 4. VALIDASI FILE
# ============================================================

required_files = {
    "Data Transformation": PATH_DATA,
    "Data Scaled": PATH_SCALED,
    "Label Cluster": PATH_LABEL,
    "Hasil Evaluation": PATH_EVALUATION,
    "Model Terpilih": PATH_MODEL_TERPILIH
}


for nama_file, path in required_files.items():

    if not path.exists():

        st.error(
            f"{nama_file} tidak ditemukan:\n{path}"
        )

        st.stop()


# ============================================================
# 5. LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    df_data = pd.read_csv(
        PATH_DATA
    )

    df_scaled = pd.read_csv(
        PATH_SCALED
    )

    df_label = pd.read_csv(
        PATH_LABEL
    )

    df_evaluation = pd.read_csv(
        PATH_EVALUATION
    )

    df_model = pd.read_csv(
        PATH_MODEL_TERPILIH
    )

    return (
        df_data,
        df_scaled,
        df_label,
        df_evaluation,
        df_model
    )


(
    df_data,
    df_scaled,
    df_label,
    df_evaluation,
    df_model
) = load_data()


# ============================================================
# 6. NORMALISASI FORMAT NIS
# ============================================================

for dataframe in [
    df_data,
    df_scaled,
    df_label
]:

    dataframe["NIS"] = (
        dataframe["NIS"]
        .astype(str)
        .str.replace(
            r"\.0$",
            "",
            regex=True
        )
        .str.strip()
    )


# ============================================================
# 7. INFORMASI MODEL TERPILIH
# ============================================================

if df_model.empty:

    st.error(
        "File model terpilih kosong."
    )

    st.stop()


model_terpilih = (
    df_model.iloc[0]
)


skenario_terpilih = str(
    model_terpilih[
        "Skenario"
    ]
)


algoritma_terpilih = str(
    model_terpilih[
        "Algoritma"
    ]
)


k_terpilih = int(
    model_terpilih[
        "k"
    ]
)


silhouette_terpilih = float(
    model_terpilih[
        "Silhouette Score"
    ]
)


dbi_terpilih = float(
    model_terpilih[
        "Davies-Bouldin Index"
    ]
)


# ============================================================
# 8. DEFINISI FITUR LIMA SKENARIO FINAL
# ============================================================

fitur_akademik = [
    "Pendidikan Agama dan Budi Pekerti",
    "Pendidikan Pancasila",
    "Bahasa Indonesia",
    "Matematika",
    "Sejarah",
    "Bahasa Inggris",
    "Pendidikan Jasmani dan Olahraga",
    "Seni Budaya",
    "Bahasa Daerah"
]


skenario_fitur = {

    "Skenario 1":
        fitur_akademik
        + [
            "Jumlah Ekstrakurikuler",
            "Nilai Ekstrakurikuler",
            "Sikap_Numerik"
        ],

    "Skenario 2": [
        "Nilai Rata-rata",
        "Jumlah Ekstrakurikuler",
        "Nilai Ekstrakurikuler",
        "Sikap_Numerik"
    ],

    "Skenario 3":
        fitur_akademik
        + [
            "Jumlah Ekstrakurikuler",
            "Nilai Ekstrakurikuler"
        ],

    "Skenario 4": [
        "Nilai Rata-rata",
        "Jumlah Ekstrakurikuler",
        "Nilai Ekstrakurikuler"
    ],

    "Skenario 5": [
        "Nilai Rata-rata",
        "Nilai Ekstrakurikuler",
        "Sikap_Numerik"
    ]
}


if skenario_terpilih not in skenario_fitur:

    st.error(
        "Skenario model terpilih "
        "tidak terdapat pada konfigurasi."
    )

    st.stop()


fitur_model = (
    skenario_fitur[
        skenario_terpilih
    ]
)


# ============================================================
# 9. MENENTUKAN KOLOM LABEL MODEL TERPILIH
# ============================================================

nomor_skenario = (
    skenario_terpilih
    .replace(
        "Skenario ",
        ""
    )
)


if algoritma_terpilih == "K-Means":

    kolom_cluster = (
        f"Cluster_KMeans_S{nomor_skenario}"
    )

elif algoritma_terpilih == "K-Medoids":

    kolom_cluster = (
        f"Cluster_KMedoids_S{nomor_skenario}"
    )

else:

    st.error(
        "Algoritma model terpilih "
        "tidak dikenali."
    )

    st.stop()


if kolom_cluster not in df_label.columns:

    st.error(
        f"Kolom cluster tidak ditemukan: "
        f"{kolom_cluster}"
    )

    st.stop()


# ============================================================
# 10. MERGE DATA ASLI DENGAN LABEL
# ============================================================

df_dashboard = (

    df_data
    .merge(

        df_label[
            [
                "NIS",
                kolom_cluster
            ]
        ],

        on="NIS",
        how="left",
        validate="one_to_one"
    )
)


df_dashboard = (
    df_dashboard.rename(
        columns={
            kolom_cluster:
                "Cluster_Internal"
        }
    )
)


df_dashboard[
    "Cluster_Internal"
] = (

    pd.to_numeric(
        df_dashboard[
            "Cluster_Internal"
        ],
        errors="coerce"
    )
    .astype("Int64")
)


# ============================================================
# 11. LABEL CLUSTER UNTUK TAMPILAN
# Cluster internal 0,1 menjadi Cluster 1,2
# Tidak mengubah hasil Modeling asli
# ============================================================

cluster_internal = sorted(
    df_dashboard[
        "Cluster_Internal"
    ]
    .dropna()
    .unique()
)


cluster_mapping = {

    nilai_internal:
        nomor_display

    for nomor_display,
        nilai_internal

    in enumerate(
        cluster_internal,
        start=1
    )
}


df_dashboard[
    "Cluster_Display"
] = (

    df_dashboard[
        "Cluster_Internal"
    ]
    .map(
        cluster_mapping
    )
    .astype("Int64")
)


df_dashboard[
    "Cluster"
] = (

    "Cluster "
    + df_dashboard[
        "Cluster_Display"
    ]
    .astype(str)
)


# ============================================================
# 12. DATA SCALED UNTUK VISUAL PROFIL
# ============================================================

df_scaled_dashboard = (

    df_scaled
    .merge(

        df_dashboard[
            [
                "NIS",
                "Cluster_Display"
            ]
        ],

        on="NIS",
        how="inner",
        validate="one_to_one"
    )
)


# ============================================================
# 13. FITUR VALID
# ============================================================

fitur_model_original = [

    fitur
    for fitur in fitur_model

    if fitur
    in df_dashboard.columns
]


fitur_model_scaled = [

    fitur
    for fitur in fitur_model

    if fitur
    in df_scaled_dashboard.columns
]


# ============================================================
# 14. DISTRIBUSI CLUSTER
# ============================================================

distribusi = (

    df_dashboard[
        "Cluster_Display"
    ]
    .value_counts()
    .sort_index()
    .rename_axis(
        "Cluster_Number"
    )
    .reset_index(
        name="Jumlah Siswa"
    )
)


distribusi[
    "Cluster"
] = (

    "Cluster "
    + distribusi[
        "Cluster_Number"
    ]
    .astype(str)
)


distribusi[
    "Persentase (%)"
] = (

    distribusi[
        "Jumlah Siswa"
    ]
    / len(
        df_dashboard
    )
    * 100

).round(2)


# ============================================================
# 15. KARAKTERISTIK CLUSTER SKALA ASLI
# ============================================================

karakteristik = (

    df_dashboard
    .groupby(
        "Cluster_Display"
    )[
        fitur_model_original
    ]
    .mean()
    .round(2)
)


karakteristik.index.name = (
    "Cluster"
)


# ============================================================
# 16. KARAKTERISTIK SCALED
# ============================================================

karakteristik_scaled = (

    df_scaled_dashboard
    .groupby(
        "Cluster_Display"
    )[
        fitur_model_scaled
    ]
    .mean()
    .round(4)
)


# ============================================================
# 17. DAFTAR CLUSTER & PENAMAAN PROFIL CLUSTER
# ============================================================

cluster_ids = sorted(
    df_dashboard[
        "Cluster_Display"
    ]
    .dropna()
    .unique()
)

# Penentuan otomatis cluster aktif (skor rata-rata lebih tinggi) & cluster pembinaan (skor lebih rendah)
skor_rata_cluster = karakteristik_scaled.mean(axis=1)
cluster_aktif_id = int(skor_rata_cluster.idxmax())
cluster_pembinaan_id = int(skor_rata_cluster.idxmin())

nama_cluster_dict = {
    cluster_aktif_id: f"Cluster {cluster_aktif_id} (Siswa Aktif & Berprestasi)",
    cluster_pembinaan_id: f"Cluster {cluster_pembinaan_id} (Siswa Perlu Pembinaan)"
}

deskripsi_cluster_dict = {
    cluster_aktif_id: (
        "Siswa pada kelompok ini memiliki capaian akademik yang baik serta aktif"
    ),
    cluster_pembinaan_id: (
        "Siswa pada kelompok ini memiliki capaian akademik yang perlu pendampingan pembinaan sekolah."
    )
}

df_dashboard["Nama Cluster"] = df_dashboard["Cluster_Display"].map(nama_cluster_dict)
distribusi["Nama Cluster"] = distribusi["Cluster_Number"].map(nama_cluster_dict)


# ============================================================
# 18. FUNGSI NAMA FITUR & REKOMENDASI PEMBINAAN
# ============================================================

def nama_fitur_bersih(fitur):

    return (
        fitur
        .replace(
            "_Numerik",
            ""
        )
        .replace(
            "_",
            " "
        )
    )


rata_sekolah = df_dashboard[fitur_model_original].mean()

def buat_rekomendasi_pembinaan(row):
    rekomendasi = []

    # 1. Aspek Akademik (Fokus Utama Evaluasi Kenaikan Kelas & Remedial Guru Mapel)
    if "Nilai Rata-rata" in row and pd.notna(row["Nilai Rata-rata"]):
        if row["Nilai Rata-rata"] < 60.0:
            rekomendasi.append("Remedial akademik intensif (Nilai di bawah KKM 60)")
        elif row["Nilai Rata-rata"] < rata_sekolah["Nilai Rata-rata"]:
            rekomendasi.append("Pendampingan belajar mata pelajaran inti")
    else:
        mapel_valid = [m for m in fitur_akademik if m in row and pd.notna(row[m])]
        if mapel_valid and row[mapel_valid].mean() < rata_sekolah[mapel_valid].mean():
            rekomendasi.append("Bimbingan belajar mata pelajaran inti")

    # 2. Aspek Non-Akademik (Konteks Pendukung Partisipasi Kegiatan Siswa)
    if "Jumlah Ekstrakurikuler" in row and pd.notna(row["Jumlah Ekstrakurikuler"]):
        if row["Jumlah Ekstrakurikuler"] == 0:
            rekomendasi.append("Arahkan wajib mengikuti minimal 1 ekstrakurikuler")
        elif "Nilai Ekstrakurikuler" in row and pd.notna(row["Nilai Ekstrakurikuler"]):
            if row["Nilai Ekstrakurikuler"] < rata_sekolah["Nilai Ekstrakurikuler"]:
                rekomendasi.append("Motivasi keaktifan kegiatan non-akademik")

    # 3. Aspek Sikap / Kedisiplinan
    if "Sikap_Numerik" in row and pd.notna(row["Sikap_Numerik"]):
        if row["Sikap_Numerik"] < 2.0:  # Sikap C
            rekomendasi.append("Konseling pembinaan kedisiplinan & tata tertib bersama wali kelas")

    if not rekomendasi:
        rekomendasi.append("Monitoring berkala oleh wali kelas & bimbingan konseling")

    return "; ".join(rekomendasi)


df_dashboard["Rekomendasi Pembinaan"] = df_dashboard.apply(
    buat_rekomendasi_pembinaan,
    axis=1
)

def cek_mapel_bawah_kkm(row, kkm=60.0):
    mapel_kurang = []
    for m in fitur_akademik:
        if m in row and pd.notna(row[m]):
            try:
                nilai = float(row[m])
                if nilai < kkm:
                    nama_pendek = (
                        m.replace("Pendidikan ", "Pend. ")
                         .replace(" dan Budi Pekerti", "")
                         .replace("Jasmani dan Olahraga", "PJOK")
                    )
                    mapel_kurang.append(f"{nama_pendek} ({nilai:.1f})")
            except:
                pass
    if not mapel_kurang:
        return "Semua >= 60 (Aman)"
    return ", ".join(mapel_kurang)

df_dashboard["Mapel < 60 (KKM)"] = df_dashboard.apply(
    cek_mapel_bawah_kkm,
    axis=1
)


# ============================================================
# 18B. FUNGSI PENDUKUNG EVALUASI CLUSTER
# ============================================================

def plot_scatter2d_cluster(df_scaled, fitur_cols, col_cluster,
                           fitur_x="Nilai Rata-rata", fitur_y="Nilai Ekstrakurikuler",
                           title="Sebaran Siswa per Cluster"):
    """
    Scatter plot 2D langsung dari dua fitur pilihan tanpa reduksi dimensi.
    """
    # Fallback jika fitur tidak ada
    tersedia = [f for f in fitur_cols if f in df_scaled.columns]
    if fitur_x not in tersedia:
        fitur_x = tersedia[0]
    if fitur_y not in tersedia or fitur_y == fitur_x:
        fitur_y = tersedia[1] if len(tersedia) > 1 else tersedia[0]

    df_plot = df_scaled[[fitur_x, fitur_y, col_cluster]].copy()
    df_plot[col_cluster] = df_plot[col_cluster].astype(str)

    fig = px.scatter(
        df_plot,
        x=fitur_x,
        y=fitur_y,
        color=col_cluster,
        title=title,
        labels={col_cluster: "Cluster"},
        color_discrete_sequence=px.colors.qualitative.Set2,
        opacity=0.8,
    )
    fig.update_traces(marker=dict(size=8, line=dict(width=0.5, color="white")))
    fig.update_layout(
        height=420,
        margin=dict(l=20, r=20, t=40, b=20),
        legend_title_text="Cluster"
    )
    return fig


def plot_silhouette_diagram(df_scaled, fitur_cols, col_cluster):
    """
    Menghasilkan diagram silhouette per-sampel untuk melihat keterpisahan cluster.
    """
    X = df_scaled[fitur_cols].fillna(0).values
    labels = df_scaled[col_cluster].astype(int).values
    
    sil_samples = silhouette_samples(X, labels)
    sil_avg = silhouette_score(X, labels)
    
    fig, ax = plt.subplots(figsize=(8, 4.5))
    y_lower = 10
    
    for clus_id in sorted(np.unique(labels)):
        cluster_vals = sil_samples[labels == clus_id]
        cluster_vals.sort()
        size_cluster = cluster_vals.shape[0]
        y_upper = y_lower + size_cluster
        
        ax.fill_betweenx(
            np.arange(y_lower, y_upper),
            0,
            cluster_vals,
            alpha=0.7,
            label=f"Cluster {clus_id}"
        )
        y_lower = y_upper + 10
        
    ax.axvline(x=sil_avg, color="red", linestyle="--", label=f"Rata-rata ({sil_avg:.3f})")
    ax.set_title("Diagram Silhouette per Siswa", fontsize=12)
    ax.set_xlabel("Koefisien Silhouette")
    ax.set_ylabel("Siswa (dikelompokkan)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    return fig


# ============================================================
# 18C. FUNGSI PREDIKSI & UJI CLUSTER SISWA BARU
# ============================================================

min_vals_model = df_data[fitur_model_original].min()
max_vals_model = df_data[fitur_model_original].max()

# HELPER BACA FILE UPLOAD (CSV / EXCEL, TERMASUK FORMAT 2 SHEET SEKOLAH) & EKSPOR EXCEL
def _parse_sheet_akademik_sekolah(df_raw):
    nis_row_idx, nis_col_idx = None, None
    for r in range(min(10, len(df_raw))):
        for c in range(min(5, df_raw.shape[1])):
            if str(df_raw.iloc[r, c]).strip().upper() == "NIS":
                nis_row_idx, nis_col_idx = r, c
                break
        if nis_row_idx is not None:
            break
    if nis_row_idx is None:
        return None

    header_col_idx = None
    for r in range(nis_row_idx, min(nis_row_idx + 6, len(df_raw))):
        row_vals = [str(v).strip().lower() for v in df_raw.iloc[r].tolist()]
        if any(v in ["rata", "rata-rata", "nilai rata-rata"] for v in row_vals):
            header_col_idx = r
            break
    if header_col_idx is None:
        return None

    col_labels = [str(v).strip() for v in df_raw.iloc[header_col_idx].tolist()]
    rata_cols = [i for i, lbl in enumerate(col_labels) if lbl.lower() in ["rata", "rata-rata", "nilai rata-rata"]]

    mapel_prefixes = {
        "Pendidikan Agama dan Budi Pekerti": ["pendidikan agama"],
        "Pendidikan Pancasila": ["pendidikan pancasila"],
        "Bahasa Indonesia": ["bahasa indonesia"],
        "Matematika": ["matematika"],
        "Sejarah": ["sejarah"],
        "Bahasa Inggris": ["bahasa inggris"],
        "Pendidikan Jasmani dan Olahraga": ["pendidikan jasmani", "pjok"],
        "Seni Budaya": ["seni budaya"],
        "Bahasa Daerah": ["bahasa daerah"],
    }
    mapel_cols = {m: [] for m in mapel_prefixes}
    for i, lbl in enumerate(col_labels):
        lbl_low = lbl.lower()
        for m_target, prefixes in mapel_prefixes.items():
            if any(lbl_low.startswith(p) for p in prefixes):
                mapel_cols[m_target].append(i)
                break

    rows = []
    for r in range(header_col_idx + 1, len(df_raw)):
        nis_raw = str(df_raw.iloc[r, nis_col_idx]).strip()
        if not nis_raw or nis_raw.lower() in ["nan", "none", "-", "nis", "#"]:
            continue
        nis_clean = nis_raw[:-2] if nis_raw.endswith(".0") else nis_raw

        def _mean_cols(col_idxs):
            vals = []
            for idx in col_idxs:
                v = str(df_raw.iloc[r, idx]).strip().replace(",", ".")
                if v not in ["", "-", "nan", "None"]:
                    try:
                        vals.append(float(v))
                    except Exception:
                        pass
            return round(float(np.mean(vals)), 2) if vals else np.nan

        rec = {"NIS": nis_clean}
        for m_target, idxs in mapel_cols.items():
            if idxs:
                rec[m_target] = _mean_cols(idxs)

        if rata_cols:
            rec["Nilai Rata-rata"] = _mean_cols(rata_cols)
        else:
            mapel_vals = [rec[m] for m in mapel_cols if m in rec and pd.notna(rec[m])]
            rec["Nilai Rata-rata"] = round(float(np.mean(mapel_vals)), 2) if mapel_vals else np.nan
        rows.append(rec)

    return pd.DataFrame(rows) if rows else None


def _parse_sheet_eskul_sekolah(df_raw):
    nis_row_idx, nis_col_idx = None, None
    for r in range(min(10, len(df_raw))):
        for c in range(min(5, df_raw.shape[1])):
            if str(df_raw.iloc[r, c]).strip().upper() == "NIS":
                nis_row_idx, nis_col_idx = r, c
                break
        if nis_row_idx is not None:
            break
    if nis_row_idx is None:
        return None

    nh_row_idx = None
    for r in range(nis_row_idx, min(nis_row_idx + 6, len(df_raw))):
        vals = [str(v).strip().upper() for v in df_raw.iloc[r].tolist()]
        if vals.count("N") >= 3 and vals.count("H") >= 3:
            nh_row_idx = r
            break
    if nh_row_idx is None:
        return None

    subheaders = [str(v).strip().upper() for v in df_raw.iloc[nh_row_idx].tolist()]
    n_cols = [i for i, v in enumerate(subheaders) if v == "N"]

    sem_row_idx = max(0, nh_row_idx - 2)
    sem_labels = df_raw.iloc[sem_row_idx].tolist()
    sem_starts = [i for i, v in enumerate(sem_labels) if "semester" in str(v).lower() or "smt" in str(v).lower()]
    if not sem_starts:
        sem_groups = [n_cols]
    else:
        sem_groups = []
        for idx_s, s_col in enumerate(sem_starts):
            end_col = sem_starts[idx_s + 1] if idx_s + 1 < len(sem_starts) else df_raw.shape[1]
            sem_groups.append([c for c in n_cols if s_col <= c < end_col])

    map_huruf = {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0}
    rows = []
    for r in range(nh_row_idx + 1, len(df_raw)):
        nis_raw = str(df_raw.iloc[r, nis_col_idx]).strip()
        if not nis_raw or nis_raw.lower() in ["nan", "none", "-", "nis", "#"]:
            continue
        nis_clean = nis_raw[:-2] if nis_raw.endswith(".0") else nis_raw

        all_vals = []
        sem_counts = []
        for grp in sem_groups:
            cnt_sem = 0
            for c_n in grp:
                v_n = str(df_raw.iloc[r, c_n]).strip().replace(",", ".")
                v_h = str(df_raw.iloc[r, c_n + 1]).strip().upper() if (c_n + 1 < df_raw.shape[1] and subheaders[c_n + 1] == "H") else ""
                num_val = None
                if v_n not in ["", "-", "nan", "None"]:
                    try:
                        num_val = float(v_n)
                    except Exception:
                        pass
                if (num_val is None or num_val <= 0) and v_h in map_huruf:
                    num_val = map_huruf[v_h]
                if num_val is not None and 0 < num_val <= 4.0:
                    all_vals.append(num_val)
                    cnt_sem += 1
            if cnt_sem > 0:
                sem_counts.append(cnt_sem)

        nilai_eskul = round(float(np.mean(all_vals)), 2) if all_vals else np.nan
        jml_eskul = int(round(float(np.mean(sem_counts)))) if sem_counts else 0
        rows.append({
            "NIS": nis_clean,
            "Nilai Ekstrakurikuler": nilai_eskul,
            "Jumlah Ekstrakurikuler": jml_eskul,
        })

    return pd.DataFrame(rows) if rows else None


def baca_file_tabel_upload(uploaded_file, sheet_key="sheet_upload_pres"):
    """
    Membaca file unggahan CSV atau Excel (.xlsx/.xls) menjadi DataFrame.
    Mendukung otomatis file Excel 2 sheet mentah sekolah (Sheet Akademik + Sheet Ekstrakurikuler).
    """
    nama_file = uploaded_file.name.lower()
    if nama_file.endswith((".xlsx", ".xls")):
        excel_file = pd.ExcelFile(uploaded_file)
        if len(excel_file.sheet_names) >= 2:
            df_akad_terdeteksi, sheet_akad_nama = None, None
            df_eskul_terdeteksi, sheet_eskul_nama = None, None
            for s_name in excel_file.sheet_names:
                df_raw = pd.read_excel(excel_file, sheet_name=s_name, header=None)
                if df_akad_terdeteksi is None:
                    res_a = _parse_sheet_akademik_sekolah(df_raw)
                    if res_a is not None:
                        df_akad_terdeteksi, sheet_akad_nama = res_a, s_name
                        continue
                if df_eskul_terdeteksi is None:
                    res_e = _parse_sheet_eskul_sekolah(df_raw)
                    if res_e is not None:
                        df_eskul_terdeteksi, sheet_eskul_nama = res_e, s_name

            if df_akad_terdeteksi is not None and df_eskul_terdeteksi is not None:
                df_gabung = df_akad_terdeteksi.merge(df_eskul_terdeteksi, on="NIS", how="inner")
                st.info(
                    f"📊 **Format Rapor Sekolah 2 Sheet Terdeteksi Otomatis:** "
                    f"Sheet **{sheet_akad_nama}** (Akademik & 9 Mapel) dan **{sheet_eskul_nama}** (Ekstrakurikuler) "
                    f"berhasil diringkas per NIS untuk **{len(df_gabung)} siswa**."
                )
                return df_gabung

        if len(excel_file.sheet_names) > 1:
            sheet_terpilih = st.selectbox(
                "Pilih Sheet Excel yang Akan Diproses",
                excel_file.sheet_names,
                key=sheet_key
            )
        else:
            sheet_terpilih = excel_file.sheet_names[0]
        return pd.read_excel(excel_file, sheet_name=sheet_terpilih)
    return pd.read_csv(uploaded_file)


def konversi_df_ke_excel_bytes(df_in):
    """Mengonversi DataFrame menjadi bytes file Excel (.xlsx)."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df_in.to_excel(writer, index=False, sheet_name="Data_Siswa")
    return buffer.getvalue()


# TAHAP KONVERSI HURUF KE NUMERIK (RAMAH GURU BK)
def konversi_nilai_huruf_ke_numerik(df_in):
    """
    Mengonversi kolom nilai Sikap dan Ekstrakurikuler yang berupa huruf (A, B, C, D)
    menjadi numerik standar sebelum proses scaling dan prediksi cluster.
    """
    df_out = df_in.copy()
    
    map_sikap = {
        "A": 3.0, "SANGAT BAIK": 3.0, "SB": 3.0,
        "B": 2.0, "BAIK": 2.0,
        "C": 1.0, "CUKUP": 1.0,
        "D": 1.0, "KURANG": 1.0
    }
    map_eskul = {
        "A": 4.0, "SANGAT BAIK": 4.0, "SB": 4.0,
        "B": 3.0, "BAIK": 3.0,
        "C": 2.0, "CUKUP": 2.0,
        "D": 1.0, "KURANG": 1.0
    }
    
    # 1. Kolom Sikap
    if "Sikap" in df_out.columns and "Sikap_Numerik" not in df_out.columns:
        df_out["Sikap_Numerik"] = df_out["Sikap"]
    
    if "Sikap_Numerik" in df_out.columns:
        def _clean_sikap(v):
            if pd.isna(v) or str(v).strip() in ["", "-"]:
                return 2.0
            v_str = str(v).strip().upper()
            if v_str in map_sikap:
                return map_sikap[v_str]
            try:
                return float(str(v).replace(",", "."))
            except:
                return 2.0
        df_out["Sikap_Numerik"] = df_out["Sikap_Numerik"].apply(_clean_sikap)
    elif "Sikap_Numerik" in fitur_model_original:
        df_out["Sikap_Numerik"] = 2.0

    # 2. Kolom Ekstrakurikuler
    if "Nilai Ekstrakurikuler" not in df_out.columns:
        for alias in ["Ekstrakurikuler", "Eskul", "Nilai Eskul", "Predikat Ekstrakurikuler"]:
            if alias in df_out.columns:
                df_out["Nilai Ekstrakurikuler"] = df_out[alias]
                break

    if "Nilai Ekstrakurikuler" in df_out.columns:
        def _clean_eskul(v):
            if pd.isna(v) or str(v).strip() in ["", "-"]:
                return 3.0
            v_str = str(v).strip().upper()
            if v_str in map_eskul:
                return map_eskul[v_str]
            try:
                return float(str(v).replace(",", "."))
            except:
                return 3.0
        df_out["Nilai Ekstrakurikuler"] = df_out["Nilai Ekstrakurikuler"].apply(_clean_eskul)

    # 3. Fitur Akademik (membersihkan tanda koma desimal Indonesia)
    for f in list(dict.fromkeys(fitur_model_original + fitur_akademik)):
        if f in df_out.columns and f not in ["Sikap_Numerik", "Nilai Ekstrakurikuler", "Jumlah Ekstrakurikuler"]:
            df_out[f] = pd.to_numeric(df_out[f].astype(str).str.replace(",", "."), errors="coerce")

    return df_out


def agregasi_data_multi_record(df_in):
    """
    Mengagregasi data jika terdapat beberapa baris per NIS (mengikuti aturan data latih):
    - Fitur numerik (Akademik & Ekstrakurikuler) dirata-rata (mean).
    - Nilai Sikap diambil modusnya, dengan pemecah tie (seri) memilih record kronologis paling bawah/terakhir.
    - Kolom metadata (Nama, Kelas, Angkatan) mengambil record terakhir.
    """
    if "NIS" not in df_in.columns or df_in["NIS"].nunique() == len(df_in):
        return df_in

    def _mode_sikap_group(series):
        s = series.dropna()
        if s.empty:
            return 2.0
        counts = s.value_counts()
        max_c = counts.max()
        candidates = counts[counts == max_c].index.tolist()
        if len(candidates) == 1:
            return candidates[0]
        for val in s.iloc[::-1]:
            if val in candidates:
                return val
        return candidates[0]

    hasil_rows = []
    kolom_numerik = list(dict.fromkeys([c for c in (fitur_model_original + fitur_akademik + ["Jumlah Ekstrakurikuler"]) if c != "Sikap_Numerik" and c in df_in.columns]))

    for nis, group in df_in.groupby("NIS", sort=False):
        row = {"NIS": str(nis)}
        for meta in ["Nama", "Kelas", "Angkatan"]:
            if meta in group.columns:
                row[meta] = group[meta].dropna().iloc[-1] if not group[meta].dropna().empty else "-"
        
        for col_num in kolom_numerik:
            row[col_num] = group[col_num].mean()
        
        if "Sikap_Numerik" in group.columns:
            row["Sikap_Numerik"] = _mode_sikap_group(group["Sikap_Numerik"])
        if "Sikap" in group.columns:
            row["Sikap"] = _mode_sikap_group(group["Sikap"])
            
        hasil_rows.append(row)

    return pd.DataFrame(hasil_rows)


def cek_peringatan_out_of_bounds(df_in):
    """
    Memeriksa apakah ada nilai fitur siswa yang berada di luar batas data latih asli (scaler.data_min_ & scaler.data_max_).
    Model tetap memprediksi, namun fitur yang keluar rentang akan menghasilkan skala < 0 atau > 1.
    """
    peringatan = []
    for col in fitur_model_original:
        if col in df_in.columns:
            b_min = float(min_vals_model[col])
            b_max = float(max_vals_model[col])
            label_col = nama_fitur_bersih(col)
            
            bawah = df_in[df_in[col] < (b_min - 1e-4)]
            if not bawah.empty:
                cnt = len(bawah)
                contoh_val = bawah[col].iloc[0]
                peringatan.append(
                    f"Fitur **{label_col}** memiliki {cnt} data bernilai di bawah batas data latih skripsi "
                    f"({contoh_val:.2f} < {b_min:.2f}). Nilai hasil skala MinMax akan bernilai **negatif (< 0.0)**."
                )
            
            atas = df_in[df_in[col] > (b_max + 1e-4)]
            if not atas.empty:
                cnt = len(atas)
                contoh_val = atas[col].iloc[0]
                peringatan.append(
                    f"Fitur **{label_col}** memiliki {cnt} data bernilai di atas batas data latih skripsi "
                    f"({contoh_val:.2f} > {b_max:.2f}). Nilai hasil skala MinMax akan bernilai **lebih dari 1.0 (> 1.0)**."
                )
    return peringatan


def skala_fitur_input(df_in):
    """
    Melakukan scaling MinMax terhadap fitur input baru berdasarkan
    nilai min dan max dari data training asli.
    """
    df_s = pd.DataFrame(index=df_in.index)
    for col in fitur_model_original:
        denom = max_vals_model[col] - min_vals_model[col]
        if denom == 0:
            df_s[col] = 0.0
        else:
            val = pd.to_numeric(df_in[col], errors="coerce").fillna(min_vals_model[col])
            df_s[col] = (val - min_vals_model[col]) / denom
    return df_s


def prediksi_cluster_siswa(df_in):
    """
    Menghitung prediksi cluster untuk data siswa baru berdasarkan jarak Euclidean
    ke centroid cluster yang sudah terbentuk (data terskalakan).
    Otomatis mengonversi huruf (A/B/C) menjadi numerik terlebih dahulu.
    """
    df_clean = konversi_nilai_huruf_ke_numerik(df_in)
    df_s = skala_fitur_input(df_clean)
    X_new = df_s[fitur_model_original].values
    
    c_ids = list(cluster_ids)
    centroids = np.array([karakteristik_scaled.loc[cid, fitur_model_scaled].values for cid in c_ids])
    
    hasil_cluster = []
    hasil_nama = []
    hasil_rekomendasi = []
    jarak_list = []
    jarak_per_c = {cid: [] for cid in c_ids}
    
    for i in range(len(df_in)):
        vec = X_new[i]
        dists = [float(np.linalg.norm(vec - c)) for c in centroids]
        
        for idx_c, cid in enumerate(c_ids):
            jarak_per_c[cid].append(round(dists[idx_c], 4))
            
        idx_min = int(np.argmin(dists))
        pred_id = c_ids[idx_min]
        
        hasil_cluster.append(pred_id)
        hasil_nama.append(nama_cluster_dict.get(pred_id, f"Cluster {pred_id}"))
        jarak_list.append(round(dists[idx_min], 4))
        
        row_dict = df_clean.iloc[i].to_dict()
        if pred_id == cluster_pembinaan_id:
            rekom = buat_rekomendasi_pembinaan(row_dict)
        else:
            rekom = "Tidak memerlukan pembinaan khusus (Siswa Aktif)"
        hasil_rekomendasi.append(rekom)
        
    df_out = df_clean.copy()
    df_out["Cluster_Display"] = hasil_cluster
    df_out["Nama Cluster"] = hasil_nama
    for cid in c_ids:
        df_out[f"Jarak ke Centroid {cid}"] = jarak_per_c[cid]
    df_out["Jarak Terdekat"] = jarak_list
    df_out["Jarak ke Centroid"] = jarak_list
    df_out["Rekomendasi Pembinaan"] = hasil_rekomendasi

    # Tambahkan keterangan remedial mata pelajaran (< 60) jika kolom mapel tersedia
    if any(m in df_clean.columns for m in fitur_akademik):
        df_out["Mapel < 60 (KKM)"] = df_clean.apply(cek_mapel_bawah_kkm, axis=1)
    elif "Nilai Rata-rata" in df_clean.columns:
        df_out["Mapel < 60 (KKM)"] = df_clean["Nilai Rata-rata"].apply(
            lambda x: "Perlu Cek Mapel (< 60)" if pd.notna(x) and float(x) < 60.0 else "Semua >= 60 (Aman)"
        )

    return df_out


# ============================================================
# 18D. MODEL SKENARIO 4 KHUSUS MENU UJI SISWA BARU (TANPA SIKAP)
# ============================================================

fitur_uji_s4 = [
    f for f in skenario_fitur["Skenario 4"]
    if f in df_data.columns and f in df_scaled.columns
]

min_vals_s4 = df_data[fitur_uji_s4].min()
max_vals_s4 = df_data[fitur_uji_s4].max()

if "Cluster_KMeans_S4" in df_label.columns and len(fitur_uji_s4) > 0:
    df_s4_merged = (
        df_scaled[["NIS"] + fitur_uji_s4]
        .merge(df_label[["NIS", "Cluster_KMeans_S4"]], on="NIS", how="inner", validate="one_to_one")
    )
    df_s4_merged["Cluster_KMeans_S4"] = pd.to_numeric(df_s4_merged["Cluster_KMeans_S4"], errors="coerce").astype("Int64")
    centroids_s4_internal = df_s4_merged.groupby("Cluster_KMeans_S4")[fitur_uji_s4].mean()

    skor_s4 = centroids_s4_internal.mean(axis=1)
    s4_aktif_internal = int(skor_s4.idxmax())
    s4_bina_internal = int(skor_s4.idxmin())

    # Petakan ke ID display dashboard (Cluster 1 = Pembinaan, Cluster 2 = Aktif) agar konsisten
    s4_display_to_centroid = {
        cluster_pembinaan_id: centroids_s4_internal.loc[s4_bina_internal, fitur_uji_s4].values,
        cluster_aktif_id: centroids_s4_internal.loc[s4_aktif_internal, fitur_uji_s4].values,
    }
else:
    s4_display_to_centroid = {}


def prediksi_cluster_siswa_s4(df_in):
    """
    Prediksi cluster untuk menu Uji Siswa Baru menggunakan K-Means Skenario 4
    (Nilai Rata-rata, Jumlah Ekstrakurikuler, Nilai Ekstrakurikuler — tanpa Sikap).
    """
    if not s4_display_to_centroid:
        return prediksi_cluster_siswa(df_in)

    df_clean = konversi_nilai_huruf_ke_numerik(df_in)
    if "Jumlah Ekstrakurikuler" not in df_clean.columns:
        df_clean["Jumlah Ekstrakurikuler"] = 1.0
    else:
        df_clean["Jumlah Ekstrakurikuler"] = pd.to_numeric(df_clean["Jumlah Ekstrakurikuler"], errors="coerce").fillna(1.0)

    df_s = pd.DataFrame(index=df_clean.index)
    for col in fitur_uji_s4:
        denom = max_vals_s4[col] - min_vals_s4[col]
        if denom == 0:
            df_s[col] = 0.0
        else:
            val = pd.to_numeric(df_clean[col], errors="coerce").fillna(min_vals_s4[col])
            df_s[col] = (val - min_vals_s4[col]) / denom

    X_new = df_s[fitur_uji_s4].values
    c_ids = list(cluster_ids)
    centroids = np.array([s4_display_to_centroid[cid] for cid in c_ids])

    hasil_cluster = []
    hasil_nama = []
    hasil_rekomendasi = []
    jarak_list = []
    jarak_per_c = {cid: [] for cid in c_ids}

    for i in range(len(df_clean)):
        vec = X_new[i]
        dists = [float(np.linalg.norm(vec - c)) for c in centroids]

        for idx_c, cid in enumerate(c_ids):
            jarak_per_c[cid].append(round(dists[idx_c], 4))

        idx_min = int(np.argmin(dists))
        pred_id = c_ids[idx_min]

        hasil_cluster.append(pred_id)
        hasil_nama.append(nama_cluster_dict.get(pred_id, f"Cluster {pred_id}"))
        jarak_list.append(round(dists[idx_min], 4))

        row_dict = df_clean.iloc[i].to_dict()
        nilai_avg = row_dict.get("Nilai Rata-rata", np.nan)
        tuntas_kkm = pd.notna(nilai_avg) and float(nilai_avg) >= 60.0

        if not tuntas_kkm:
            rekom = buat_rekomendasi_pembinaan(row_dict)
        elif pred_id == cluster_pembinaan_id:
            rekom = "Akademik tuntas (>= 60 KKM); dorongan keaktifan ekstrakurikuler sebagai pelengkap"
        else:
            rekom = "Tuntas KKM (>= 60) & aktif non-akademik (Kandidat Program Unggulan / Tutor Sebaya)"
        hasil_rekomendasi.append(rekom)

    df_out = df_clean.copy()
    df_out["Status Akademik (KKM 60)"] = df_clean["Nilai Rata-rata"].apply(
        lambda x: "Perlu Pembinaan Akademik (< 60)" if pd.notna(x) and float(x) < 60.0 else "Tuntas KKM (>= 60)"
    ) if "Nilai Rata-rata" in df_clean.columns else "-"
    df_out["Cluster_Display"] = hasil_cluster
    df_out["Nama Cluster"] = hasil_nama
    for cid in c_ids:
        df_out[f"Jarak ke Centroid {cid}"] = jarak_per_c[cid]
    df_out["Jarak Terdekat"] = jarak_list
    df_out["Jarak ke Centroid"] = jarak_list
    df_out["Rekomendasi Pembinaan"] = hasil_rekomendasi

    if any(m in df_clean.columns for m in fitur_akademik):
        df_out["Mapel < 60 (KKM)"] = df_clean.apply(cek_mapel_bawah_kkm, axis=1)
    elif "Nilai Rata-rata" in df_clean.columns:
        df_out["Mapel < 60 (KKM)"] = df_clean["Nilai Rata-rata"].apply(
            lambda x: "Perlu Cek Mapel (< 60)" if pd.notna(x) and float(x) < 60.0 else "Semua >= 60 (Aman)"
        )

    return df_out


# ============================================================
# 19. SIDEBAR
# ============================================================

with st.sidebar:

    if PATH_LOGO.exists():
        col_l, col_c, col_r = st.columns([1, 2, 1])
        with col_c:
            st.image(str(PATH_LOGO), width=160)  # slightly larger and centered

    else:

        st.info(
            "Logo belum tersedia. "
            "Simpan sebagai "
            "assets/logo_frateran.png"
        )


    st.title(
        "SMA KATOLIK FRATERAN SURABAYA"
    )

    st.caption(
        "Dashboard Pengelompokan Profil Siswa"
    )

    st.divider()


    menu = st.radio(
        "NAVIGASI",
        [
            "Dashboard",
            "Profil Cluster",
            "Keterpisahan Cluster",
            "Program Pembinaan & Unggulan",
            "Data Siswa",
            "Uji Siswa Baru",
            "Download Data"
        ]
    )


    st.divider()

    with st.container(
        border=True
    ):

        st.markdown(
            f"### {k_terpilih} Cluster"
        )

        st.write(
            f"**Cluster {cluster_aktif_id}:** Siswa Aktif"
        )

        st.write(
            f"**Cluster {cluster_pembinaan_id}:** Perlu Pembinaan"
        )


# ============================================================
# 20. DASHBOARD UTAMA
# ============================================================

if menu == "Dashboard":

    st.title(
        "Dashboard Pengelompokan Profil Siswa"
    )

    st.divider()


    # ========================================================
    # KPI (FOKUS USER STAKEHOLDER TANPA DBI & SILHOUETTE)
    # ========================================================

    jml_aktif = len(df_dashboard[df_dashboard["Cluster_Display"] == cluster_aktif_id])
    jml_bina = len(df_dashboard[df_dashboard["Cluster_Display"] == cluster_pembinaan_id])

    col1, col2, col3 = (
        st.columns(3)
    )


    with col1:

        st.metric(
            "Total Siswa",
            len(df_dashboard)
        )

    with col2:

        st.metric(
            f"Cluster {cluster_aktif_id} (Siswa Aktif)",
            f"{jml_aktif} Siswa"
        )


    with col3:

        st.metric(
            f"Cluster {cluster_pembinaan_id} (Perlu Pembinaan)",
            f"{jml_bina} Siswa"
        )

        
    # ========================================================
    # DISTRIBUSI & PERBANDINGAN KARAKTERISTIK ANTAR CLUSTER
    # ========================================================

    kiri, kanan = st.columns(
        [1, 1.25]
    )

    with kiri:

        with st.container(
            border=True
        ):

            st.subheader(
                "Distribusi Cluster Siswa"
            )

            

            fig_distribusi = px.pie(
                distribusi,
                names="Nama Cluster",
                values="Jumlah Siswa",
                color="Nama Cluster",
                hole=0.45,
                color_discrete_sequence=px.colors.qualitative.Set2
            )

            fig_distribusi.update_traces(
                textposition="inside",
                textinfo="percent+value",
                texttemplate="%{value} Siswa<br>(%{percent})",
                hovertemplate="<b>%{label}</b><br>Jumlah: %{value} Siswa<br>Proporsi: %{percent}<extra></extra>"
            )

            fig_distribusi.update_layout(
                height=400,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=-0.15,
                    xanchor="center",
                    x=0.5
                ),
                margin=dict(
                    l=10,
                    r=10,
                    t=20,
                    b=20
                )
            )

            st.plotly_chart(
                fig_distribusi,
                use_container_width=True
            )

    with kanan:

        with st.container(
            border=True
        ):

            st.subheader(
                "Perbandingan Karakteristik Antar Cluster"
            )


            profil_asli = (
                karakteristik
                .reset_index()
                .melt(
                    id_vars=[
                        "Cluster"
                    ],
                    var_name="Atribut",
                    value_name="Nilai"
                )
            )

            profil_asli[
                "Nama Cluster"
            ] = (
                profil_asli[
                    "Cluster"
                ]
                .map(
                    nama_cluster_dict
                )
            )

            profil_asli[
                "Atribut"
            ] = (
                profil_asli[
                    "Atribut"
                ]
                .apply(
                    nama_fitur_bersih
                )
            )

            profil_asli = profil_asli[~profil_asli["Atribut"].astype(str).str.contains("Sikap", case=False, na=False)]

            fig_profile = px.bar(
                profil_asli,
                x="Atribut",
                y="Nilai",
                color="Nama Cluster",
                barmode="group",
                text_auto=".2f"
            )

            fig_profile.update_layout(
                height=400,
                xaxis_title="",
                yaxis_title="Nilai Rata-rata",
                legend_title="",
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1
                ),
                margin=dict(
                    l=20,
                    r=20,
                    t=20,
                    b=20
                )
            )

            st.plotly_chart(
                fig_profile,
                use_container_width=True
            )

    # ========================================================
    # KOMPOSISI & KARAKTERISTIK DATA TIAP CLUSTER
    # ========================================================

    st.subheader(
        "Komposisi & Karakteristik Data Tiap Cluster"
    )


    cluster_col = st.columns(
        len(cluster_ids)
    )


    for index, cluster_id in enumerate(
        cluster_ids
    ):

        data_cluster = (

            df_dashboard[

                df_dashboard[
                    "Cluster_Display"
                ]
                == cluster_id
            ]
        )


        with cluster_col[index]:

            with st.container(
                border=True
            ):

                st.markdown(
                    f"### {nama_cluster_dict[cluster_id]}"
                )


                jumlah_cluster = (
                    len(data_cluster)
                )


                persentase_cluster = (

                    jumlah_cluster
                    / len(df_dashboard)
                    * 100
                )


                st.metric(
                    "Jumlah Siswa",
                    f"{jumlah_cluster} Siswa ({persentase_cluster:.2f}%)"
                )


                if cluster_id == cluster_pembinaan_id:
                    st.error(
                        f"**Status: Cluster {cluster_id} Harus Dibina** — "
                        "Memiliki rata-rata capaian lebih rendah dibandingkan Cluster Aktif."
                    )
                else:
                    st.info(
                        f"**Status: Cluster {cluster_id} Aktif** — "
                        "Memiliki performa akademik dan keaktifan yang baik."
                    )


                for fitur in [f for f in fitur_model_original if "Sikap" not in f]:

                    nilai = (
                        karakteristik
                        .loc[
                            cluster_id,
                            fitur
                        ]
                    )


                    st.write(
                        f"**{nama_fitur_bersih(fitur)}**: {nilai:.2f}"
                    )


    st.write("")



# ============================================================
# 21. PROFIL CLUSTER
# ============================================================

elif menu == "Profil Cluster":

    st.title(
        "Profil dan Karakteristik Cluster"
    )

    st.divider()


    # ========================================================
    # PILIH CLUSTER
    # ========================================================

    cluster_select = st.selectbox(
        "Pilih Cluster",
        cluster_ids,
        format_func=lambda x: nama_cluster_dict.get(x, f"Cluster {x}")
    )


    # ========================================================
    # DATA CLUSTER TERPILIH
    # ========================================================

    data_cluster = df_dashboard[
        df_dashboard["Cluster_Display"]
        == cluster_select
    ].copy()


    # ========================================================
    # INFO STATUS CLUSTER TERPILIH
    # ========================================================

    if cluster_select == cluster_pembinaan_id:
        st.warning(
            f"**{nama_cluster_dict[cluster_select]}**: {deskripsi_cluster_dict[cluster_select]}"
        )
    else:
        st.success(
            f"**{nama_cluster_dict[cluster_select]}**: {deskripsi_cluster_dict[cluster_select]}"
        )


    # ========================================================
    # HITUNG NILAI RINGKAS
    # ========================================================

    jumlah_siswa_cluster = len(
        data_cluster
    )


    nilai_rata_akademik = (
        data_cluster["Nilai Rata-rata"].mean()
        if "Nilai Rata-rata"
        in data_cluster.columns
        else None
    )


    nilai_rata_ekskul = (
        data_cluster[
            "Nilai Ekstrakurikuler"
        ].mean()
        if "Nilai Ekstrakurikuler"
        in data_cluster.columns
        else None
    )


    nilai_rata_sikap = (
        data_cluster[
            "Sikap_Numerik"
        ].mean()
        if "Sikap_Numerik"
        in data_cluster.columns
        else None
    )


    # ========================================================
    # KPI CLUSTER
    # ========================================================

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            label="Jumlah Siswa",
            value=jumlah_siswa_cluster
        )
        

    with c2:
        if nilai_rata_akademik is not None:
            st.metric(
                label="Nilai Rata-rata",
                value=f"{nilai_rata_akademik:.2f}"
            )
            
        else:
            st.metric(
                label="Nilai Rata-rata",
                value="-"
            )

    with c3:
        if nilai_rata_ekskul is not None:
            st.metric(
                label="Nilai Ekstrakurikuler",
                value=f"{nilai_rata_ekskul:.2f}"
            )
           
        else:
            st.metric(
                label="Nilai Ekstrakurikuler",
                value="-"
            )


    st.write("")


    # ========================================================
    # BAGIAN KARAKTERISTIK DAN DISTRIBUSI
    # ========================================================

    kiri, kanan = st.columns(
        [1.15, 1]
    )


    # ========================================================
    # KARAKTERISTIK CLUSTER
    # ========================================================

    with kiri:

        with st.container(
            border=True
        ):

            st.subheader(
                f"Karakteristik Data {nama_cluster_dict[cluster_select]}"
            )

            profil_cluster = (
                karakteristik
                .loc[
                    cluster_select
                ]
                .reset_index()
            )
            profil_cluster = profil_cluster[~profil_cluster["index"].astype(str).str.contains("Sikap", case=False, na=False)]


            profil_cluster.columns = [
                "Atribut",
                "Nilai Rata-rata"
            ]


            profil_cluster[
                "Atribut"
            ] = (
                profil_cluster[
                    "Atribut"
                ]
                .apply(
                    nama_fitur_bersih
                )
            )


            st.dataframe(
                profil_cluster,
                use_container_width=True,
                hide_index=True
            )


            # =================================================
            # GRAFIK KARAKTERISTIK
            # =================================================

            fig_karakteristik = px.bar(
                profil_cluster,
                x="Nilai Rata-rata",
                y="Atribut",
                orientation="h",
                text="Nilai Rata-rata"
            )


            fig_karakteristik.update_traces(
                texttemplate="%{text:.2f}",
                textposition="outside"
            )


            fig_karakteristik.update_layout(
                height=330,
                showlegend=False,
                xaxis_title="Nilai Rata-rata",
                yaxis_title="",
                margin=dict(
                    l=10,
                    r=40,
                    t=10,
                    b=10
                )
            )


            st.plotly_chart(
                fig_karakteristik,
                use_container_width=True
            )


    # ========================================================
    # DISTRIBUSI KELAS
    # ========================================================

    with kanan:

        with st.container(
            border=True
        ):

            st.subheader(
                "Distribusi Kelas"
            )




            if (
                "Kelas"
                in data_cluster.columns
            ):

                distribusi_kelas = (
                    data_cluster[
                        "Kelas"
                    ]
                    .value_counts()
                    .rename_axis(
                        "Kelas"
                    )
                    .reset_index(
                        name="Jumlah Siswa"
                    )
                )


                fig_kelas = px.bar(
                    distribusi_kelas,
                    x="Kelas",
                    y="Jumlah Siswa",
                    text="Jumlah Siswa"
                )


                fig_kelas.update_traces(
                    textposition="outside"
                )


                fig_kelas.update_layout(
                    height=350,
                    showlegend=False,
                    xaxis_title="Kelas",
                    yaxis_title="Jumlah Siswa",
                    margin=dict(
                        l=20,
                        r=20,
                        t=10,
                        b=20
                    )
                )


                st.plotly_chart(
                    fig_kelas,
                    use_container_width=True
                )

            else:

                st.info(
                    "Informasi kelas tidak tersedia."
                )


    # ========================================================
    # TOP 10 SISWA CLUSTER TERPILIH
    # ========================================================

    st.write("")
    if cluster_select == cluster_aktif_id:
        st.subheader(f"🏆 Top 10 Siswa Capaian Tertinggi ({nama_cluster_dict[cluster_select]})")
        sort_cols = [c for c in ["Nilai Rata-rata", "Nilai Ekstrakurikuler"] if c in data_cluster.columns]
        df_top10 = data_cluster.sort_values(by=sort_cols, ascending=[False] * len(sort_cols)).head(10).copy()
        label_rank = "Peringkat"
    else:
        st.subheader(f"⚠️ Top 10 Siswa Prioritas Pendampingan ({nama_cluster_dict[cluster_select]})")

        sort_cols = [c for c in ["Nilai Rata-rata", "Nilai Ekstrakurikuler"] if c in data_cluster.columns]
        df_top10 = data_cluster.sort_values(by=sort_cols, ascending=[True] * len(sort_cols)).head(10).copy()
        label_rank = "Prioritas"

    df_top10.insert(0, label_rank, [f"#{i+1}" for i in range(len(df_top10))])

    kolom_tampil_cluster = [
        label_rank,
        "NIS",
        "Nama",
        "Nama Siswa",
        "Kelas",
        "Angkatan",
        "Nilai Rata-rata",
        "Jumlah Ekstrakurikuler",
        "Nilai Ekstrakurikuler"
    ]

    kolom_tampil_cluster = [
        kolom
        for kolom in kolom_tampil_cluster
        if kolom in df_top10.columns
    ]

    st.dataframe(
        df_top10[kolom_tampil_cluster],
        use_container_width=True,
        hide_index=True
    )

# ============================================================
# 21A. MENU: KETERPISAHAN CLUSTER
# ============================================================

elif menu == "Keterpisahan Cluster":

    st.title("Visualisasi Keterpisahan Cluster")
    st.divider()

    col_vis1, col_vis2 = st.columns(2)

    with col_vis1:
        with st.container(border=True):
            st.subheader("1. Sebaran Siswa 2 Dimensi (Scatter Plot Cluster)")

            # Scatter Plot 2D: Nilai Rata-rata vs Nilai Ekstrakurikuler
            col_sx, col_sy = st.columns(2)
            with col_sx:
                sumbu_x = st.selectbox(
                    "Sumbu X (Akademik)",
                    ["Nilai Rata-rata"],
                    index=0,
                    format_func=nama_fitur_bersih,
                    key="scatter_2d_x"
                )
            with col_sy:
                sumbu_y = st.selectbox(
                    "Sumbu Y (Non-Akademik)",
                    ["Nilai Ekstrakurikuler"],
                    index=0,
                    format_func=nama_fitur_bersih,
                    key="scatter_2d_y"
                )

            df_plot_2d = df_dashboard[[sumbu_x, sumbu_y, "Cluster_Display", "Nama Cluster"]].copy()
            df_plot_2d["Nama Cluster"] = df_plot_2d["Cluster_Display"].map(nama_cluster_dict).astype(str)

            warna_map = {
                nama_cluster_dict[cluster_pembinaan_id]: "#7b1fa2",
                nama_cluster_dict[cluster_aktif_id]: "#00897b"
            }

            fig_2d = px.scatter(
                df_plot_2d,
                x=sumbu_x,
                y=sumbu_y,
                color="Nama Cluster",
                color_discrete_map=warna_map,
                title="Visualisasi 2D Sebaran Siswa",
                labels={
                    sumbu_x: nama_fitur_bersih(sumbu_x),
                    sumbu_y: nama_fitur_bersih(sumbu_y),
                    "Nama Cluster": "Cluster"
                },
                opacity=0.85
            )

            fig_2d.update_traces(
                marker=dict(size=8, line=dict(width=0.5, color="white")),
                selector=dict(mode='markers')
            )

            # Centroids (Silang Merah)
            c_pembinaan = df_plot_2d[df_plot_2d["Cluster_Display"] == cluster_pembinaan_id]
            c_aktif = df_plot_2d[df_plot_2d["Cluster_Display"] == cluster_aktif_id]

            fig_2d.add_trace(
                go.Scatter(
                    x=[c_pembinaan[sumbu_x].mean(), c_aktif[sumbu_x].mean()],
                    y=[c_pembinaan[sumbu_y].mean(), c_aktif[sumbu_y].mean()],
                    mode="markers",
                    marker=dict(
                        size=14,
                        color="red",
                        symbol="x",
                        line=dict(width=2.5, color="black")
                    ),
                    name="Centroids"
                )
            )

            fig_2d.update_layout(
                height=450,
                margin=dict(l=20, r=20, t=40, b=20),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="center",
                    x=0.5
                ),
                xaxis=dict(title=nama_fitur_bersih(sumbu_x), gridcolor="#f0f0f0"),
                yaxis=dict(title=nama_fitur_bersih(sumbu_y), gridcolor="#f0f0f0")
            )
            st.plotly_chart(fig_2d, use_container_width=True)

    with col_vis2:
        with st.container(border=True):
            st.subheader("2. Perbandingan Rentang Nilai Antar Cluster")

            pilihan_fitur_box = [f for f in fitur_model_original if f in df_dashboard.columns and "Sikap" not in f]
            default_box = pilihan_fitur_box.index("Nilai Rata-rata") if "Nilai Rata-rata" in pilihan_fitur_box else 0

            fitur_box = st.selectbox(
                "Pilih Aspek / Nilai yang Dibandingkan",
                pilihan_fitur_box,
                index=default_box,
                format_func=nama_fitur_bersih,
                key="box_fitur"
            )

            df_box = df_dashboard[[fitur_box, "Cluster_Display", "Nama Cluster"]].copy()
            df_box["Nama Cluster"] = df_box["Cluster_Display"].map(nama_cluster_dict).astype(str)

            fig_box = px.box(
                df_box,
                x="Nama Cluster",
                y=fitur_box,
                color="Nama Cluster",
                color_discrete_map=warna_map,
                title=f"Rentang Nilai: {nama_fitur_bersih(fitur_box)}",
                labels={
                    fitur_box: nama_fitur_bersih(fitur_box),
                    "Nama Cluster": "Cluster"
                },
                points="all",
            )
            fig_box.update_traces(jitter=0.2, marker=dict(size=5, opacity=0.6))
            fig_box.update_layout(
                height=450,
                margin=dict(l=20, r=20, t=40, b=20),
                showlegend=False,
                xaxis_title="",
                yaxis_title=nama_fitur_bersih(fitur_box),
            )
            st.plotly_chart(fig_box, use_container_width=True)

    st.write("")
    with st.container(border=True):
        st.markdown(
            "📋 **Panduan Interpretasi Grafik:**\n\n"
            "- **Titik Sebaran Siswa**: Setiap titik mewakili satu siswa. Titik berwarna **Ungu** berada pada klaster yang capaiannya tertinggal (perlu pembinaan), sedangkan titik berwarna **Toska** menunjukkan siswa dengan performa seimbang dan unggul.\n"
            "- **Tanda Silang Merah (Centroid)**: Menunjukkan titik profil rata-rata masing-masing kelompok. Semakin jauh jarak antar tanda silang merah, semakin kuat dan tegas keterpisahan kelompok profil siswa.\n"
            "- **Box Plot (Rentang Nilai)**: Garis horizontal di tengah kotak adalah nilai tengah (*Median*). Jika kotak Cluster Pembinaan berada jauh di bawah Cluster Aktif, indikator tersebut merupakan pembeda utama yang paling perlu diintervensi."
        )


# ============================================================
# 21B. MENU KHUSUS: PROGRAM PEMBINAAN & PROGRAM UNGGULAN
# ============================================================

elif menu == "Program Pembinaan & Unggulan":

    st.title("Program Tindak Lanjut: Pembinaan Khusus & Program Unggulan")
    st.divider()

    tab_bina, tab_unggul = st.tabs([
        f"Program Pembinaan Khusus (Cluster {cluster_pembinaan_id})",
        f"Program Unggulan & Pengembangan Lanjutan (Cluster {cluster_aktif_id})"
    ])

    # --------------------------------------------------------
    # TAB 1: SISWA PERLU PEMBINAAN
    # --------------------------------------------------------
    with tab_bina:
        st.subheader(f"Daftar Siswa Perlu Pembinaan (Cluster {cluster_pembinaan_id})")
        df_pembinaan = df_dashboard[
            df_dashboard["Cluster_Display"] == cluster_pembinaan_id
        ].copy()

        # Karakteristik
        with st.container(border=True):
            st.markdown(f"##### Karakteristik Capaian Cluster {cluster_pembinaan_id}")

            fitur_bina_tampil = [f for f in fitur_model_original if "Sikap" not in f]
            tabel_karakteristik_bina = pd.DataFrame({
                "Indikator Data": [nama_fitur_bersih(f) for f in fitur_bina_tampil],
                f"Nilai Rata-rata (Cluster {cluster_pembinaan_id})": [
                    karakteristik.loc[cluster_pembinaan_id, f] for f in fitur_bina_tampil
                ]
            })

            st.dataframe(
                tabel_karakteristik_bina,
                use_container_width=True,
                hide_index=True
            )

        st.write("")

        # Rekomendasi
        st.markdown("##### Rekomendasi Tindak Lanjut Pembinaan")
        jml_bina_remedial = int(df_pembinaan["Rekomendasi Pembinaan"].str.contains("KKM 60|remedial", case=False, na=False).sum())
        jml_bina_akademik = int(df_pembinaan["Rekomendasi Pembinaan"].str.contains("belajar|akademik", case=False, na=False).sum())
        jml_bina_ekskul = int(df_pembinaan["Rekomendasi Pembinaan"].str.contains("ekstrakurikuler|non-akademik", case=False, na=False).sum())

        r1, r2, r3 = st.columns(3)
        with r1:
            with st.container(border=True):
                st.markdown("#### 1. Remedial Akademik")
                st.metric("Prioritas Remedial (< 60)", f"{jml_bina_remedial} Siswa")
                st.write(
                    "- Koordinasi langsung dengan Guru Pengampu mata pelajaran terkait untuk penuntasan tugas & remedial nilai.\n"
                    "- Pengawalan intensif menjelang masa kenaikan kelas / pembagian rapor."
                )
        with r2:
            with st.container(border=True):
                st.markdown("#### 2. Pendampingan Belajar")
                st.metric("Siswa Butuh Bimbingan", f"{jml_bina_akademik} Siswa")
                st.write(
                    "- Pendampingan belajar mandiri / klinik mata pelajaran bagi capaian akademik di bawah rata-rata angkatan.\n"
                    "- Pembentukan kelompok belajar sebaya (*peer tutoring*) bersama siswa Cluster Aktif."
                )
        with r3:
            with st.container(border=True):
                st.markdown("#### 3. Konteks Non-Akademik")
                st.metric("Siswa Perlu Dorongan", f"{jml_bina_ekskul} Siswa")
                st.write(
                    "- Pemantauan keaktifan ekstrakurikuler sebagai informasi pendukung minat dan bakat siswa.\n"
                    "- Pendampingan wali kelas untuk penguatan motivasi dan pembinaan kedisiplinan."
                )

        st.write("")
        st.markdown(f"##### Daftar Siswa yang Harus Dibina (Cluster {cluster_pembinaan_id})")

        f_bina1, f_bina2 = st.columns([1, 2])
        with f_bina1:
            if "Kelas" in df_pembinaan.columns:
                kelas_bina_list = ["Semua"] + sorted(
                    df_pembinaan["Kelas"].dropna().astype(str).unique().tolist()
                )
                pilih_kelas_bina = st.selectbox("Filter Kelas", kelas_bina_list, key="bina_kelas")
            else:
                pilih_kelas_bina = "Semua"

        with f_bina2:
            cari_bina = st.text_input("Cari NIS", key="bina_nis")

        if pilih_kelas_bina != "Semua":
            df_pembinaan = df_pembinaan[
                df_pembinaan["Kelas"].astype(str) == pilih_kelas_bina
            ]

        if cari_bina:
            kondisi = df_pembinaan["NIS"].astype(str).str.contains(cari_bina, case=False, na=False)
            df_pembinaan = df_pembinaan[kondisi]

        if "Nilai Rata-rata" in df_pembinaan.columns:
            df_pembinaan = df_pembinaan.sort_values(by="Nilai Rata-rata", ascending=True)

        st.info(f"Total **{len(df_pembinaan)} siswa** pada daftar pembinaan khusus (diurutkan dari nilai akademik terendah).")

        kolom_pembinaan = [
            "NIS", "Nama", "Nama Siswa", "Kelas", "Angkatan",
            "Nilai Rata-rata", "Mapel < 60 (KKM)",
            "Nilai Ekstrakurikuler", "Jumlah Ekstrakurikuler",
            "Rekomendasi Pembinaan"
        ]
        kolom_pembinaan = [k for k in kolom_pembinaan if k in df_pembinaan.columns]

        st.dataframe(
            df_pembinaan[kolom_pembinaan],
            use_container_width=True,
            hide_index=True
        )

        csv_bina_filtered = df_pembinaan[kolom_pembinaan].to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label=f"📥 Unduh Daftar Pembinaan ({pilih_kelas_bina}) CSV",
            data=csv_bina_filtered,
            file_name=f"daftar_pembinaan_{pilih_kelas_bina.replace(' ', '_')}.csv",
            mime="text/csv",
            key="dl_bina_pres"
        )

    # --------------------------------------------------------
    # TAB 2: SISWA AKTIF & BERPRESTASI (PROGRAM UNGGULAN)
    # --------------------------------------------------------
    with tab_unggul:
        st.subheader(f"Daftar Siswa Aktif & Berprestasi (Cluster {cluster_aktif_id})")

        df_unggul = df_dashboard[
            df_dashboard["Cluster_Display"] == cluster_aktif_id
        ].copy()

        # Karakteristik
        with st.container(border=True):
            st.markdown(f"##### Karakteristik Capaian Cluster {cluster_aktif_id}")
    

            fitur_unggul_tampil = [f for f in fitur_model_original if "Sikap" not in f]
            tabel_karakteristik_unggul = pd.DataFrame({
                "Indikator Data": [nama_fitur_bersih(f) for f in fitur_unggul_tampil],
                f"Nilai Rata-rata (Cluster {cluster_aktif_id})": [
                    karakteristik.loc[cluster_aktif_id, f] for f in fitur_unggul_tampil
                ]
            })

            st.dataframe(
                tabel_karakteristik_unggul,
                use_container_width=True,
                hide_index=True
            )

        st.write("")

        # Rekomendasi Program Unggulan
        st.markdown("##### Rekomendasi Program Unggulan & Pengembangan Lanjutan")
        u_col1, u_col2, u_col3 = st.columns(3)

        with u_col1:
            with st.container(border=True):
                st.markdown("#### 1. Peer Tutoring (Tutor Sebaya)")
                st.metric("Potensi Tutor Sebaya", f"{len(df_unggul)} Siswa")
                st.write(
                    "- Diberdayakan menjadi fasilitator belajar kelompok bagi teman-teman di Cluster Pembinaan.\n"
                    "- Mengasah kepemimpinan, komunikasi, dan empati sosial siswa berprestasi."
                )

        with u_col2:
            with st.container(border=True):
                st.markdown("#### 2. Delegasi Lomba & Olimpiade")
                st.metric("Kandidat Delegasi", f"{len(df_unggul)} Siswa")
                st.write(
                    "- Pembinaan intensif untuk seleksi delegasi sekolah di OSN, O2SN, FLS2N, dan lomba akademik/non-akademik bergengsi.\n"
                    "- Menyalurkan potensi optimal siswa agar berprestasi di tingkat kota maupun nasional."
                )

        with u_col3:
            with st.container(border=True):
                st.markdown("#### 3. Kaderisasi Kepemimpinan")
                st.metric("Kader Pemimpin Sekolah", f"{len(df_unggul)} Siswa")
                st.write(
                    "- Direkomendasikan sebagai pengurus OSIS, MPK, atau koordinator/ketua ekstrakurikuler.\n"
                    "- Menjadi teladan (*role model*) dalam kedisiplinan dan budaya prestasi sekolah."
                )

        st.write("")
        st.markdown(f"##### Daftar Siswa Program Unggulan (Cluster {cluster_aktif_id})")

        f_unggul1, f_unggul2 = st.columns([1, 2])
        with f_unggul1:
            if "Kelas" in df_unggul.columns:
                kelas_unggul_list = ["Semua"] + sorted(
                    df_unggul["Kelas"].dropna().astype(str).unique().tolist()
                )
                pilih_kelas_unggul = st.selectbox("Filter Kelas", kelas_unggul_list, key="unggul_kelas")
            else:
                pilih_kelas_unggul = "Semua"

        with f_unggul2:
            cari_unggul = st.text_input("Cari NIS", key="unggul_nis")

        if pilih_kelas_unggul != "Semua":
            df_unggul = df_unggul[
                df_unggul["Kelas"].astype(str) == pilih_kelas_unggul
            ]

        if cari_unggul:
            kondisi_u = df_unggul["NIS"].astype(str).str.contains(cari_unggul, case=False, na=False)
            df_unggul = df_unggul[kondisi_u]

        st.success(f"Total **{len(df_unggul)} siswa** pada daftar program unggulan & pengembangan lanjutan.")

        kolom_unggul = [
            "NIS", "Nama", "Nama Siswa", "Kelas", "Angkatan",
            "Nilai Rata-rata", "Jumlah Ekstrakurikuler", "Nilai Ekstrakurikuler"
        ]
        kolom_unggul = [k for k in kolom_unggul if k in df_unggul.columns]

        st.dataframe(
            df_unggul[kolom_unggul],
            use_container_width=True,
            hide_index=True
        )

        csv_unggul_filtered = df_unggul[kolom_unggul].to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label=f"📥 Unduh Daftar Program Unggulan ({pilih_kelas_unggul}) CSV",
            data=csv_unggul_filtered,
            file_name=f"daftar_unggulan_{pilih_kelas_unggul.replace(' ', '_')}.csv",
            mime="text/csv",
            key="dl_unggul_pres"
        )


# ============================================================
# 22. DATA SISWA
# ============================================================

elif menu == "Data Siswa":

    st.title(
        "Data dan Pencarian Siswa"
    )

    st.divider()


    # ========================================================
    # FILTER
    # ========================================================

    f1, f2, f3, f4 = (
        st.columns(4)
    )


    with f1:

        keyword_nis = st.text_input(
            "Cari NIS"
        )


    with f2:

        if (
            "Kelas"
            in df_dashboard.columns
        ):

            daftar_kelas = (

                ["Semua"]

                + sorted(

                    df_dashboard[
                        "Kelas"
                    ]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
            )


            kelas_filter = st.selectbox(
                "Kelas",
                daftar_kelas
            )

        else:

            kelas_filter = "Semua"


    with f3:

        if (
            "Angkatan"
            in df_dashboard.columns
        ):

            daftar_angkatan = (

                ["Semua"]

                + sorted(

                    df_dashboard[
                        "Angkatan"
                    ]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
            )


            angkatan_filter = st.selectbox(
                "Angkatan",
                daftar_angkatan
            )

        else:

            angkatan_filter = "Semua"


    with f4:

        cluster_filter = st.selectbox(

            "Cluster",

            ["Semua"] + cluster_ids,

            format_func=lambda x:
                (
                    "Semua Cluster"
                    if x == "Semua"
                    else nama_cluster_dict.get(x, f"Cluster {x}")
                )
        )


    hasil = (
        df_dashboard.copy()
    )


    # ========================================================
    # FILTER NIS / NAMA
    # ========================================================

    if keyword_nis:

        kondisi_cari = (
            hasil["NIS"]
            .astype(str)
            .str.contains(
                keyword_nis,
                case=False,
                na=False
            )
        )

        hasil = hasil[kondisi_cari]


    # ========================================================
    # FILTER KELAS
    # ========================================================

    if (
        kelas_filter
        != "Semua"
    ):

        hasil = (

            hasil[

                hasil[
                    "Kelas"
                ]
                .astype(str)

                == kelas_filter
            ]
        )


    # ========================================================
    # FILTER ANGKATAN
    # ========================================================

    if (
        angkatan_filter
        != "Semua"
    ):

        hasil = (

            hasil[

                hasil[
                    "Angkatan"
                ]
                .astype(str)

                == angkatan_filter
            ]
        )


    # ========================================================
    # FILTER CLUSTER
    # ========================================================

    if (
        cluster_filter
        != "Semua"
    ):

        hasil = (

            hasil[

                hasil[
                    "Cluster_Display"
                ]

                == cluster_filter
            ]
        )


    st.info(
        f"{len(hasil)} siswa ditemukan"
    )


    kolom_tampil = [
        "NIS",
        "Nama",
        "Nama Siswa",
        "Kelas",
        "Angkatan",
        "Nilai Rata-rata",
        "Jumlah Ekstrakurikuler",
        "Nilai Ekstrakurikuler",
        "Nama Cluster"
    ]


    kolom_tampil = [

        kolom

        for kolom
        in kolom_tampil

        if kolom
        in hasil.columns
    ]


    st.dataframe(

        hasil[
            kolom_tampil
        ],

        use_container_width=True,

        hide_index=True
    )


    # ========================================================
    # DETAIL INDIVIDU
    # ========================================================

    if len(hasil) == 1:

        siswa = hasil.iloc[0]


        st.subheader(
            "Detail Profil Siswa"
        )


        with st.container(
            border=True
        ):

            d1, d2, d3, d4 = (
                st.columns(4)
            )


            with d1:

                st.metric(
                    "NIS",
                    siswa["NIS"]
                )


            with d2:

                st.metric(
                    "Kelas",
                    siswa.get(
                        "Kelas",
                        "-"
                    )
                )


            with d3:

                st.metric(
                    "Angkatan",
                    siswa.get(
                        "Angkatan",
                        "-"
                    )
                )


            with d4:

                st.metric(
                    "Hasil Cluster",
                    siswa["Nama Cluster"]
                )


            if siswa["Cluster_Display"] == cluster_pembinaan_id:
                st.warning(
                    f"**Status Kelompok:** Tergolong ke dalam {nama_cluster_dict[cluster_pembinaan_id]}."
                )
            else:
                st.success(
                    f"**Status Kelompok:** Tergolong ke dalam {nama_cluster_dict[cluster_aktif_id]}."
                )


            st.divider()


            fitur_detail_tampil = [f for f in fitur_model_original if "Sikap" not in f]
            detail_cols = st.columns(
                len(
                    fitur_detail_tampil
                )
            )


            for index, fitur in enumerate(
                fitur_detail_tampil
            ):

                with detail_cols[index]:

                    nilai = siswa[
                        fitur
                    ]


                    if pd.notna(nilai):

                        st.metric(

                            nama_fitur_bersih(
                                fitur
                            ),

                            f"{nilai:.2f}"
                        )


# ============================================================
# 22B. UJI SISWA BARU (INPUT FORM SATUAN & BATCH CSV)
# ============================================================

elif menu == "Uji Siswa Baru":

    st.title("Uji dan Prediksi Profil Siswa Baru")
    st.divider()

    tab_satuan, tab_batch = st.tabs(["Input 1 Siswa (Simulasi Mandiri)", "Upload CSV / Excel Siswa Baru (Banyak Siswa)"])

    # --------------------------------------------------------
    # TAB 1: INPUT SATUAN
    # --------------------------------------------------------
    with tab_satuan:
        st.subheader("Simulasi Penentuan Cluster 1 Siswa")
        with st.container(border=True):
            st.markdown("##### 1. Data Identitas Siswa")
            c_id1, c_id2, c_id3 = st.columns(3)
            with c_id1:
                input_nis = st.text_input("NIS Siswa", value="20001")
            with c_id2:
                daftar_kelas_opsi = sorted(df_dashboard["Kelas"].dropna().astype(str).unique().tolist()) if "Kelas" in df_dashboard.columns else ["X-1", "X-2", "X-3", "XI-1", "XII-1"]
                input_kelas = st.selectbox("Kelas", daftar_kelas_opsi)
            with c_id3:
                daftar_angkatan_opsi = sorted(df_dashboard["Angkatan"].dropna().astype(str).unique().tolist()) if "Angkatan" in df_dashboard.columns else ["2024/2025"]
                input_angkatan = st.selectbox("Angkatan", daftar_angkatan_opsi)

            st.divider()
            st.markdown("##### 2. Indikator Nilai Siswa Sesuai Model")
            st.caption(
                "📌 **Format Input:** "
                "Nilai Ekstrakurikuler berupa **huruf predikat (A, B, C, D)** "
                "atau nilai desimal. Sistem otomatis mengonversinya menjadi angka standar model klaster. "
            )

            data_input_satuan = {
                "NIS": input_nis,
                "Kelas": input_kelas,
                "Angkatan": input_angkatan
            }

            kolom_input_fitur = st.columns(len(fitur_uji_s4))

            for idx, f in enumerate(fitur_uji_s4):
                with kolom_input_fitur[idx]:
                    label_bersih = nama_fitur_bersih(f)
                    if "Nilai Ekstrakurikuler" in f:
                        opsi_eskul = st.selectbox(
                            f"{label_bersih}",
                            [
                                "Sangat Baik (A) - Nilai 4.0",
                                "Baik (B) - Nilai 3.0",
                                "Cukup (C) - Nilai 2.0",
                                "Kurang (D) - Nilai 1.0",
                                "Input Desimal Khusus (Gabungan)"
                            ],
                            index=1,
                            key=f"input_{f}"
                        )
                        map_eskul = {
                            "Sangat Baik (A) - Nilai 4.0": 4.0,
                            "Baik (B) - Nilai 3.0": 3.0,
                            "Cukup (C) - Nilai 2.0": 2.0,
                            "Kurang (D) - Nilai 1.0": 1.0
                        }
                        if opsi_eskul in map_eskul:
                            data_input_satuan[f] = map_eskul[opsi_eskul]
                        else:
                            val_eskul_num = st.number_input(
                                f"Nilai Desimal {label_bersih} (0.0 - 4.0)",
                                min_value=0.0,
                                max_value=4.0,
                                value=3.5,
                                step=0.01,
                                key=f"input_des_{f}"
                            )
                            data_input_satuan[f] = float(val_eskul_num)
                    elif "Jumlah Ekstrakurikuler" in f:
                        val_num = st.number_input(
                            f"{label_bersih}",
                            min_value=0,
                            max_value=10,
                            value=1,
                            step=1,
                            key=f"input_{f}"
                        )
                        data_input_satuan[f] = int(val_num)
                    else:
                        val_num = st.number_input(
                            f"{label_bersih} (0 - 100)",
                            min_value=0.0,
                            max_value=100.0,
                            value=78.5,
                            step=0.5,
                            key=f"input_{f}"
                        )
                        data_input_satuan[f] = float(val_num)

            st.write("")
            opsi_mapel_kkm = st.multiselect(
                "📚 Mata Pelajaran di Bawah KKM (< 60) [Opsional — untuk Keterangan Remedial]",
                fitur_akademik,
                default=[],
                key="input_mapel_kkm_pres"
            )
            st.write("")
            btn_prediksi = st.button("🚀 Prediksi Kelompok Profil Siswa", type="primary", use_container_width=True)

        if btn_prediksi:
            df_single = pd.DataFrame([data_input_satuan])
            df_hasil_single = prediksi_cluster_siswa_s4(df_single)
            
            pred_cluster = df_hasil_single["Cluster_Display"].iloc[0]
            pred_nama = df_hasil_single["Nama Cluster"].iloc[0]
            pred_rekom = df_hasil_single["Rekomendasi Pembinaan"].iloc[0]
            
            # Ambil nilai jarak ke masing-masing centroid
            j_c1 = df_hasil_single["Jarak ke Centroid 1"].iloc[0] if "Jarak ke Centroid 1" in df_hasil_single.columns else None
            j_c2 = df_hasil_single["Jarak ke Centroid 2"].iloc[0] if "Jarak ke Centroid 2" in df_hasil_single.columns else None

            st.write("")
            with st.container(border=True):
                st.subheader("Hasil Analisis Pengelompokan")
                
                # Menampilkan 4 metrik perbandingan jarak ke centroid
                if j_c1 is not None and j_c2 is not None:
                    h1, h2, h3, h4 = st.columns(4)
                    with h1:
                        st.metric("NIS", f"{input_nis}")
                    with h2:
                        st.metric("Hasil Prediksi", f"Cluster {pred_cluster}")
                    with h3:
                        delta_c1 = "Terdekat" if pred_cluster == 1 else ""
                        st.metric("Jarak ke Centroid 1", f"{j_c1:.4f}", delta=delta_c1, delta_color="normal")
                    with h4:
                        delta_c2 = "Terdekat" if pred_cluster == 2 else ""
                        st.metric("Jarak ke Centroid 2", f"{j_c2:.4f}", delta=delta_c2, delta_color="normal")
                else:
                    h1, h2, h3 = st.columns(3)
                    with h1:
                        st.metric("NIS", f"{input_nis}")
                    with h2:
                        st.metric("Hasil Prediksi", f"Cluster {pred_cluster}")
                    with h3:
                        st.metric("Tingkat Kedekatan (Jarak)", f"{df_hasil_single['Jarak ke Centroid'].iloc[0]}")

                st.write("")
                nilai_rata_input = data_input_satuan.get("Nilai Rata-rata", 0.0)
                tuntas_akademik = (nilai_rata_input >= 60.0) and (len(opsi_mapel_kkm) == 0)

                # Fokus Utama Guru BK: Status Akademik (KKM 60), dengan Cluster K-Means sebagai pelengkap
                if not tuntas_akademik:
                    st.error(
                        f"🚨 **Prioritas Pembinaan Akademik (Di Bawah KKM < 60)**\n\n"
                        f"Nilai rata-rata ({nilai_rata_input:.2f}) atau mata pelajaran terpilih masih di bawah batas KKM 60. "
                        f"Segera koordinasikan dengan guru pengampu untuk remedial akademik.\n\n"
                        f"📌 **Konteks Pelengkap (Model Klaster):** Siswa berada di **{pred_nama}**."
                    )
                    st.warning(
                        f"📋 **Rekomendasi Tindak Lanjut untuk Siswa Ini:**\n\n"
                        f"{pred_rekom}"
                    )
                elif pred_cluster == cluster_pembinaan_id:
                    st.success(
                        f"✅ **Status Utama Akademik: Tuntas KKM (≥ 60)** — Nilai Rata-rata: **{nilai_rata_input:.2f}**\n\n"
                        f"Secara akademik siswa **tidak memerlukan remedial atau pembinaan akademik mendesak**."
                    )
                    st.info(
                        f"📌 **Konteks Pelengkap (Non-Akademik / Klaster):** Model menempatkan siswa pada **Cluster {pred_cluster}** "
                        f"karena capaian ekstrakurikuler berada di tingkat standar/perlu dorongan keaktifan, bukan karena kendala nilai akademik.\n\n"
                        f"📋 **Saran Tindak Lanjut:** {pred_rekom}"
                    )
                else:
                    st.success(
                        f"🌟 **Status Utama Akademik: Tuntas KKM (≥ 60) & Aktif ({pred_nama})**\n\n"
                        f"Siswa memiliki capaian akademik tuntas (**{nilai_rata_input:.2f}**) serta keaktifan non-akademik yang unggul."
                    )
                    st.info(
                        f"💡 **Saran:** Siswa dapat diikutsertakan sebagai tutor sebaya (*peer tutor*) bagi teman-temannya yang membutuhkan pendampingan."
                    )

                # Keterangan Remedial Mata Pelajaran (< 60)
                if opsi_mapel_kkm:
                    st.warning(
                        f"📚 **Keterangan Remedial Mata Pelajaran (Di Bawah KKM < 60):** "
                        f"{', '.join(opsi_mapel_kkm)} — *(Koordinasikan siswa dengan guru pengampu mata pelajaran terkait)*."
                    )
                elif "Nilai Rata-rata" in data_input_satuan and data_input_satuan["Nilai Rata-rata"] < 60.0:
                    st.warning(
                        "📚 **Keterangan Remedial Akademik:** Nilai rata-rata berada di bawah KKM (< 60). "
                        "Guru BK disarankan memeriksa rincian mata pelajaran yang belum tuntas bersama wali kelas."
                    )
                else:
                    st.info("📚 **Status KKM Akademik:** Tidak ada catatan mata pelajaran di bawah KKM 60.")

    # --------------------------------------------------------
    # TAB 2: UPLOAD FILE CSV / EXCEL
    # --------------------------------------------------------
    with tab_batch:
        st.subheader("Unggah File CSV / Excel")

        # Template CSV & Excel Ramah Guru BK (Skenario 4: tanpa kolom Sikap)
        row_t1 = {"NIS": "20001", "Kelas": "XII - A", "Angkatan": "2024/2025"}
        row_t2 = {"NIS": "20002", "Kelas": "XII - A", "Angkatan": "2024/2025"}
        for f in fitur_uji_s4:
            if "Nilai Ekstrakurikuler" in f:
                row_t1[f] = "A"
                row_t2[f] = "B"
            elif "Jumlah Ekstrakurikuler" in f:
                row_t1[f] = 2
                row_t2[f] = 1
            else:
                row_t1[f] = 85.50
                row_t2[f] = 74.20
        contoh_template = pd.DataFrame([row_t1, row_t2])
        
        csv_template_bytes = contoh_template.to_csv(index=False).encode("utf-8-sig")
        xlsx_template_bytes = konversi_df_ke_excel_bytes(contoh_template)

        col_tpl1, col_tpl2 = st.columns(2)
        with col_tpl1:
            st.download_button(
                label="📥 Unduh Template CSV Siswa Baru",
                data=csv_template_bytes,
                file_name="template_siswa_baru.csv",
                mime="text/csv",
                use_container_width=True
            )
        with col_tpl2:
            st.download_button(
                label="📥 Unduh Template Excel (.xlsx) Siswa Baru",
                data=xlsx_template_bytes,
                file_name="template_siswa_baru.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )



        st.write("")
        uploaded_file = st.file_uploader("Pilih file CSV atau Excel siswa baru", type=["csv", "xlsx", "xls"], key="uploader_pres")

        if uploaded_file is not None:
            try:
                df_upload = baca_file_tabel_upload(uploaded_file, sheet_key="sheet_upload_pres")
                
                # Konversi otomatis huruf (A/B/C) menjadi numerik dan penyesuaian nama kolom alias
                df_upload = konversi_nilai_huruf_ke_numerik(df_upload)

                # Jika Jumlah Ekstrakurikuler tidak ada di CSV, isi default 1 agar tetap ramah Guru BK
                if "Jumlah Ekstrakurikuler" in fitur_uji_s4 and "Jumlah Ekstrakurikuler" not in df_upload.columns:
                    df_upload["Jumlah Ekstrakurikuler"] = 1

                missing_cols = [f for f in fitur_uji_s4 if f not in df_upload.columns]

                if missing_cols:
                    st.error(
                        f"❌ **File CSV Belum Lengkap!** Kolom berikut wajib tersedia di dalam file:\n"
                        f"- " + "\n- ".join([nama_fitur_bersih(m) for m in missing_cols])
                    )
                else:
                    if "NIS" in df_upload.columns:
                        df_upload["NIS"] = df_upload["NIS"].astype(str).str.replace(r"\.0$", "", regex=True)
                    
                    # 1. Validasi: Tolak baris dengan nilai kosong pada fitur wajib Skenario 4
                    baris_kosong = df_upload[fitur_uji_s4].isna().any(axis=1)
                    if baris_kosong.any():
                        jml_kosong = baris_kosong.sum()
                        nis_kosong = df_upload.loc[baris_kosong, "NIS"].tolist()[:5] if "NIS" in df_upload.columns else []
                        st.error(
                            f"❌ **Validasi Gagal (Data Ditolak):** Ditemukan **{jml_kosong} baris** dengan data nilai kosong / tidak lengkap. "
                            f"(Contoh NIS: {', '.join(nis_kosong)}). Sama seperti tahap pembersihan data latih di Bab IV, seluruh record wajib lengkap."
                        )
                    else:
                        # 2. Validasi: Tolak nilai di luar batas absolut
                        pesan_invalid = []
                        for col in fitur_uji_s4:
                            lbl = nama_fitur_bersih(col)
                            if "Nilai Ekstrakurikuler" in col:
                                invalid = df_upload[(df_upload[col] < 0.0) | (df_upload[col] > 4.0)]
                                if not invalid.empty:
                                    pesan_invalid.append(f"Fitur **{lbl}** memiliki {len(invalid)} data di luar rentang valid 0.0 – 4.0.")
                            elif "Jumlah Ekstrakurikuler" in col:
                                invalid = df_upload[(df_upload[col] < 0) | (df_upload[col] > 10)]
                                if not invalid.empty:
                                    pesan_invalid.append(f"Fitur **{lbl}** memiliki {len(invalid)} data di luar rentang valid 0 – 10.")
                            else:
                                invalid = df_upload[(df_upload[col] < 0.0) | (df_upload[col] > 100.0)]
                                if not invalid.empty:
                                    pesan_invalid.append(f"Fitur **{lbl}** memiliki {len(invalid)} data di luar rentang valid 0.0 – 100.0.")
                        
                        if pesan_invalid:
                            st.error("❌ **Validasi Rentang Gagal (Data Ditolak):**\n- " + "\n- ".join(pesan_invalid))
                        else:
                            # 3. Agregasi multi-record jika ada beberapa baris per NIS
                            total_baris_mentah = len(df_upload)
                            df_upload = agregasi_data_multi_record(df_upload)
                            total_siswa_unik = len(df_upload)
                            
                            if total_siswa_unik < total_baris_mentah:
                                st.info(
                                    f"ℹ️ **Agregasi Multi-Record Terdeteksi:** Terdeteksi {total_baris_mentah} baris riwayat yang berhasil "
                                    f"diagregasi menjadi **{total_siswa_unik} siswa unik** (Rata-rata numerik sesuai Bab IV)."
                                )

                            df_hasil_batch = prediksi_cluster_siswa_s4(df_upload)
                    
                            total_siswa_baru = len(df_hasil_batch)
                            jml_tuntas_kkm = int((df_hasil_batch["Nilai Rata-rata"] >= 60.0).sum()) if "Nilai Rata-rata" in df_hasil_batch.columns else 0
                            jml_remedial_kkm = total_siswa_baru - jml_tuntas_kkm
                            jml_aktif_baru = len(df_hasil_batch[df_hasil_batch["Cluster_Display"] == cluster_aktif_id])
                            jml_bina_baru = len(df_hasil_batch[df_hasil_batch["Cluster_Display"] == cluster_pembinaan_id])

                            st.success(f"Berhasil memproses **{total_siswa_baru} siswa baru** (Fokus Utama KKM 60 + Profil Pelengkap Skenario 4)!")

                            u1, u2, u3, u4 = st.columns(4)
                            with u1:
                                st.metric("Total Siswa Baru", f"{total_siswa_baru} Siswa")
                            with u2:
                                st.metric("Perlu Pembinaan (< 60 KKM)", f"{jml_remedial_kkm} Siswa ({(jml_remedial_kkm/total_siswa_baru*100):.1f}%)")
                            with u3:
                                st.metric("Tuntas KKM (>= 60)", f"{jml_tuntas_kkm} Siswa ({(jml_tuntas_kkm/total_siswa_baru*100):.1f}%)")
                            with u4:
                                st.metric(f"Klaster Aktif (Pelengkap)", f"{jml_aktif_baru} Siswa ({(jml_aktif_baru/total_siswa_baru*100):.1f}%)")

                            st.write("")
                            st.subheader("Tabel Hasil Prediksi Siswa Baru")
                            
                            kolom_jarak = [f"Jarak ke Centroid {cid}" for cid in cluster_ids if f"Jarak ke Centroid {cid}" in df_hasil_batch.columns]
                            kolom_tampil_prediksi = ["NIS", "Nama", "Kelas", "Angkatan"] + fitur_uji_s4 + ["Status Akademik (KKM 60)", "Mapel < 60 (KKM)"] + kolom_jarak + ["Nama Cluster", "Rekomendasi Pembinaan"]
                            kolom_tampil_prediksi = [c for c in kolom_tampil_prediksi if c in df_hasil_batch.columns]
                            
                            st.dataframe(
                                df_hasil_batch[kolom_tampil_prediksi],
                                use_container_width=True,
                                hide_index=True
                            )

                            csv_hasil_batch = df_hasil_batch.to_csv(index=False).encode("utf-8-sig")
                            xlsx_hasil_batch = konversi_df_ke_excel_bytes(df_hasil_batch)
                            dl_b1, dl_b2 = st.columns(2)
                            with dl_b1:
                                st.download_button(
                                    label="📥 Unduh Hasil Pengelompokan (CSV)",
                                    data=csv_hasil_batch,
                                    file_name="hasil_prediksi_siswa_baru.csv",
                                    mime="text/csv",
                                    type="primary",
                                    use_container_width=True
                                )
                            with dl_b2:
                                st.download_button(
                                    label="📥 Unduh Hasil Pengelompokan (Excel .xlsx)",
                                    data=xlsx_hasil_batch,
                                    file_name="hasil_prediksi_siswa_baru.xlsx",
                                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                    use_container_width=True
                                )

            except Exception as e:
                st.error(f"Gagal memproses file: {e}")


# ============================================================
# 23. DOWNLOAD DATA
# ============================================================

elif menu == "Download Data":

    st.title(
        "Download Data"
    )



    st.divider()


    # ========================================================
    # HASIL CLUSTERING
    # ========================================================

    with st.container(
        border=True
    ):

        st.subheader(
            "Hasil Pengelompokan Seluruh Siswa"
        )

        df_download = (
            df_dashboard.copy()
        )


        kolom_internal = [
            "Cluster_Internal",
            "Cluster_Display"
        ]


        df_download = (

            df_download.drop(

                columns=[
                    kolom

                    for kolom
                    in kolom_internal

                    if kolom
                    in df_download.columns
                ]
            )
        )


        csv_cluster = (

            df_download
            .to_csv(
                index=False
            )
            .encode(
                "utf-8-sig"
            )
        )


        st.download_button(

            label=(
                "Unduh Hasil Pengelompokan Siswa CSV"
            ),

            data=csv_cluster,

            file_name=(
                "hasil_clustering_siswa.csv"
            ),

            mime="text/csv",

            use_container_width=True
        )


    # ========================================================
    # DAFTAR SISWA PERLU PEMBINAAN
    # ========================================================

    with st.container(
        border=True
    ):

        st.subheader(
            f"Daftar Siswa Perlu Pembinaan (Cluster {cluster_pembinaan_id})"
        )


        df_download_bina = (
            df_dashboard[
                df_dashboard["Cluster_Display"] == cluster_pembinaan_id
            ]
            .drop(
                columns=[
                    kolom
                    for kolom in kolom_internal
                    if kolom in df_dashboard.columns
                ]
            )
        )


        csv_bina = (
            df_download_bina
            .to_csv(
                index=False
            )
            .encode(
                "utf-8-sig"
            )
        )


        st.download_button(

            label=(
                "Unduh Daftar Siswa Perlu Pembinaan CSV"
            ),

            data=csv_bina,

            file_name=(
                "daftar_siswa_perlu_pembinaan.csv"
            ),

            mime="text/csv",

            use_container_width=True
        )


    # ========================================================
    # DAFTAR SISWA PROGRAM UNGGULAN
    # ========================================================

    with st.container(
        border=True
    ):

        st.subheader(
            f"Daftar Siswa Program Unggulan (Cluster {cluster_aktif_id})"
        )


        df_download_unggul = (
            df_dashboard[
                df_dashboard["Cluster_Display"] == cluster_aktif_id
            ]
            .drop(
                columns=[
                    kolom
                    for kolom in kolom_internal
                    if kolom in df_dashboard.columns
                ]
            )
        )


        csv_unggul = (
            df_download_unggul
            .to_csv(
                index=False
            )
            .encode(
                "utf-8-sig"
            )
        )


        st.download_button(

            label=(
                "Unduh Daftar Siswa Program Unggulan CSV"
            ),

            data=csv_unggul,

            file_name=(
                "daftar_siswa_program_unggulan.csv"
            ),

            mime="text/csv",

            use_container_width=True
        )