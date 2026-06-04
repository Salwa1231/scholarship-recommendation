import streamlit as st
import pandas as pd
import tempfile
import os

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from sklearn.metrics.pairwise import cosine_similarity

SKILL_LIST = [
    "python", "machine learning", "deep learning", "data science",
    "nlp", "computer vision", "tensorflow", "pytorch", "sql",
    "tableau", "power bi", "flask", "django", "streamlit",
    "leadership", "organization", "public speaking", "research",
    "statistics", "data analysis"
]

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Rekomendasi Beasiswa AI",
    page_icon="🎓",
    layout="wide"
)

# ==========================================
# FUNGSI-FUNGSI UTAMA
# ==========================================

def extract_text_from_pdf(pdf_path):
    """Ekstrak teks dari file PDF CV."""
    try:
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + " "
        return text.strip()
    except Exception as e:
        st.error(f"Gagal membaca PDF: {e}")
        return ""


def extract_skills(cv_text):
    cv_lower = cv_text.lower()
    found_skills = []
    for skill in SKILL_LIST:
        if skill.lower() in cv_lower:
            found_skills.append(skill)
    return found_skills


def get_gap_analysis(cv_skills, scholarship_text):
    scholarship_text = scholarship_text.lower()
    required_skills = [s for s in SKILL_LIST if s.lower() in scholarship_text]
    missing = list(set(required_skills) - set(cv_skills))
    return required_skills, missing


def load_scholarships_from_csv(csv_path="dataset_beasiswa.csv"):
    """Load data beasiswa dari CSV dan konversi ke format model."""
    df = pd.read_csv(csv_path, sep=";", engine="python")
    df.columns = df.columns.str.strip()  # PERBAIKAN: hapus spasi tersembunyi di nama kolom

    nama_col   = "nama_beasiswa" if "nama_beasiswa" in df.columns else "nama"
    syarat_col = "syarat"        if "syarat"        in df.columns else "syarat_text"

    df["matching_text"] = (
        df[nama_col].fillna("") + " " +
        df.get("jenjang",  pd.Series([""] * len(df))).fillna("") + " " +
        df.get("bidang",   pd.Series([""] * len(df))).fillna("") + " " +
        df[syarat_col].fillna("") + " " +
        df.get("benefit",  pd.Series([""] * len(df))).fillna("")
    )

    scholarships = []
    for _, row in df.iterrows():
        scholarships.append({
            "id":       row.get("id", "B000"),
            "nama":     row[nama_col],
            "syarat":   row["matching_text"],
            "benefit":  str(row.get("benefit",  "Lihat situs resmi")),
            "deadline": str(row.get("deadline", "N/A")),
            "ipk_min":  row.get("ipk_min",  0.0),
            "jenjang":  str(row.get("jenjang",  "S1")),
            "url":      str(row.get("url",      "#")),
        })

    documents = [s["syarat"] for s in scholarships]
    return scholarships, documents


@st.cache_resource
def load_model():
    """Load Sentence-BERT (di-cache agar tidak reload setiap klik)."""
    return SentenceTransformer('all-MiniLM-L6-v2')


def run_hybrid(cv_text, documents, scholarships, model, alpha=0.3, beta=0.7):
    """Jalankan Hybrid BM25 + Sentence-BERT, return list hasil ranking."""

    # BM25
    tokenized_docs = [doc.lower().split() for doc in documents]
    bm25 = BM25Okapi(tokenized_docs)
    bm25_scores = bm25.get_scores(cv_text.lower().split())

    bm25_min, bm25_max = min(bm25_scores), max(bm25_scores)
    bm25_norm = [
        (s - bm25_min) / (bm25_max - bm25_min) if bm25_max > bm25_min else 0
        for s in bm25_scores
    ]

    # Sentence-BERT
    doc_embeddings = model.encode(documents, show_progress_bar=False)
    cv_embedding   = model.encode([cv_text],  show_progress_bar=False)
    semantic_scores = cosine_similarity(cv_embedding, doc_embeddings)[0]

    sem_min, sem_max = min(semantic_scores), max(semantic_scores)
    semantic_norm = [
        (s - sem_min) / (sem_max - sem_min) if sem_max > sem_min else 0
        for s in semantic_scores
    ]

    # Fusion
    results = []
    for i, s in enumerate(scholarships):
        final_score = (alpha * bm25_norm[i]) + (beta * semantic_norm[i])
        results.append({
            **s,
            "bm25_score":     round(bm25_norm[i], 4),
            "semantic_score": round(semantic_norm[i], 4),
            "final_score":    round(final_score, 4),
            "match_pct":      round(final_score * 100, 1),
        })

    return sorted(results, key=lambda x: x["final_score"], reverse=True)


# ==========================================
# TAMPILAN UI
# ==========================================

st.markdown("# 🎓 Sistem Rekomendasi Beasiswa")
st.markdown("**Upload CV kamu → AI akan mencocokkan dengan beasiswa yang paling sesuai**")
st.divider()

# Sidebar
with st.sidebar:
    st.header("⚙️ Pengaturan")
    csv_file = st.text_input(
        "Path file CSV beasiswa",
        value="dataset_beasiswa.csv",
        help="Pastikan file CSV ada di folder yang sama dengan app.py"
    )
    top_n = st.slider("Tampilkan top-N rekomendasi", 1, 10, 5)
    alpha = st.slider("Bobot BM25 (kata kunci)", 0.0, 1.0, 0.3, 0.1)
    beta  = round(1.0 - alpha, 1)
    st.caption(f"Bobot Semantic otomatis: {beta}")
    st.divider()
    st.markdown("**Tentang Model:**")
    st.caption("🔵 BM25 — cocokkan kata kunci")
    st.caption("🟣 Sentence-BERT — cocokkan makna")
    st.caption("⚡ Hybrid — gabungan keduanya")

col_upload, col_result = st.columns([1, 2], gap="large")

with col_upload:
    st.subheader("📄 Upload CV")
    uploaded_file = st.file_uploader(
        "Pilih file PDF CV kamu",
        type=["pdf"],
        help="Format PDF saja"
    )

    if uploaded_file:
        st.success(f"✅ File: `{uploaded_file.name}`")
        st.caption(f"Ukuran: {uploaded_file.size / 1024:.1f} KB")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        cv_text = extract_text_from_pdf(tmp_path)
        cv_skills = extract_skills(cv_text)
        os.unlink(tmp_path)

        if cv_text:
            with st.expander("👁️ Preview teks CV"):
                st.text(cv_text[:600] + "...")
        else:
            st.error("Gagal membaca teks dari PDF.")
            cv_text = None

        st.subheader("🧠 Skill yang Terdeteksi")
        if cv_skills:
            st.success(", ".join(cv_skills))
        else:
            st.warning("Belum ada skill yang terdeteksi.")

        if cv_text and st.button("🔍 Cari Beasiswa Cocok", type="primary", use_container_width=True):
            with col_result:
                st.subheader("🏆 Hasil Rekomendasi")

                with st.spinner("Memuat model AI..."):
                    model = load_model()

                with st.spinner("Menganalisis CV dan mencocokkan beasiswa..."):
                    try:
                        scholarships, documents = load_scholarships_from_csv(csv_file)
                        results = run_hybrid(cv_text, documents, scholarships, model, alpha, beta)
                    except FileNotFoundError:
                        st.error(f"File `{csv_file}` tidak ditemukan. Pastikan path-nya benar.")
                        st.stop()

                st.success(f"Ditemukan {len(results)} beasiswa, menampilkan top {top_n}!")

                for i, res in enumerate(results[:top_n], 1):
                    match = res["match_pct"]
                    required_skills, missing_skills = get_gap_analysis(cv_skills, res["syarat"])

                    if match >= 70:
                        badge = "🟢"
                    elif match >= 40:
                        badge = "🟡"
                    else:
                        badge = "🔴"

                    with st.container(border=True):
                        c1, c2 = st.columns([3, 1])
                        with c1:
                            st.markdown(f"### {i}. {res['nama']}")
                            st.caption(f"📅 Deadline: `{res['deadline']}` &nbsp;|&nbsp; 🎓 Jenjang: `{res['jenjang']}` &nbsp;|&nbsp; 📊 IPK Min: `{res['ipk_min']}`")
                            st.markdown(f"💰 **Benefit:** {res['benefit']}")
                            st.markdown(f"🔗 [Lihat Info Resmi]({res['url']})")

                            # PERBAIKAN: Gap Analysis sekarang tampil di dalam card
                            st.markdown("#### 🎯 Gap Analysis")
                            if missing_skills:
                                st.warning("Skill yang belum dimiliki: " + ", ".join(missing_skills))
                            else:
                                st.success("CV sudah memenuhi seluruh skill utama.")

                            # PERBAIKAN: Alasan rekomendasi sekarang di dalam card & loop
                            st.markdown("#### 🤖 Alasan Rekomendasi")
                            reason = []
                            if res["semantic_score"] > 0.7:
                                reason.append("CV memiliki kemiripan semantik tinggi dengan syarat beasiswa.")
                            if res["bm25_score"] > 0.5:
                                reason.append("Banyak kata kunci yang cocok dengan persyaratan.")
                            if len(cv_skills) > 0:
                                reason.append(f"Ditemukan {len(cv_skills)} skill relevan pada CV.")
                            for r in reason:
                                st.write("•", r)

                        with c2:
                            st.metric(
                                label=f"{badge} Match Score",
                                value=f"{match}%"
                            )
                            st.caption(f"BM25: {res['bm25_score']:.2f}")
                            st.caption(f"Semantic: {res['semantic_score']:.2f}")

                st.divider()

                st.subheader("📊 Tabel Perbandingan Semua Beasiswa")
                df_show = pd.DataFrame([{
                    "Beasiswa":  r["nama"],
                    "Match %":   r["match_pct"],
                    "BM25":      r["bm25_score"],
                    "Semantik":  r["semantic_score"],
                    "Deadline":  r["deadline"],
                    "IPK Min":   r["ipk_min"],
                } for r in results])
                st.dataframe(df_show, use_container_width=True, hide_index=True)

                csv_out = df_show.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Hasil (.csv)",
                    data=csv_out,
                    file_name="hasil_rekomendasi.csv",
                    mime="text/csv"
                )

    else:
        with col_result:
            st.subheader("📋 Petunjuk Penggunaan")
            st.info("""
            1. **Upload CV** dalam format PDF di panel kiri
            2. Klik tombol **Cari Beasiswa Cocok**
            3. Tunggu model AI menganalisis CV kamu
            4. Lihat hasil rekomendasi beasiswa yang paling sesuai!
            """)

            st.markdown("---")
            st.subheader("📁 Dataset Beasiswa")
            try:
                df_preview = pd.read_csv(
                    csv_file if 'csv_file' in dir() else "dataset_beasiswa.csv",
                    sep=";"  # PERBAIKAN: pakai separator yang benar
                )
                df_preview.columns = df_preview.columns.str.strip()
                nama_col = "nama_beasiswa" if "nama_beasiswa" in df_preview.columns else "nama"
                st.caption(f"Total: {len(df_preview)} beasiswa tersedia")
                st.dataframe(
                    df_preview[[nama_col, "jenjang", "ipk_min", "deadline"]],
                    use_container_width=True,
                    hide_index=True
                )
            except FileNotFoundError:
                st.warning("File dataset_beasiswa.csv belum ditemukan di folder ini.")