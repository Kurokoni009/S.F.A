import csv
import math
import random

JUMLAH_POHON = 50
MAX_DEPTH = 10
SEED = 42

FITUR_ANGKA = [
    "hari_angka",
    "jam",
    "menit",
    "jumlah_scan_aktif",
    "durasi_berjalan_menit",
]
FITUR_KATEGORI = ["id_ruangan", "id_matkul"]
LABEL_NAMA = {
    0: "Tersedia",
    1: "Aktif Digunakan",
    2: "Baru Saja Selesai",
}


# 1. MEMBACA CSV & ENCODING FITUR
def baca_csv(nama_file):
    with open(nama_file, mode="r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def encode_fitur(data):
    """Ubah kolom angka + one-hot encoding kolom kategori menjadi matriks angka."""
    pilihan_kategori = {
        kol: sorted({baris[kol] for baris in data})
        for kol in FITUR_KATEGORI
    }
    nama_fitur = list(FITUR_ANGKA)
    for kol in FITUR_KATEGORI:
        nama_fitur.extend(f"{kol}_{val}" for val in pilihan_kategori[kol])

    X = []
    for baris in data:
        vektor = [float(baris[kol]) for kol in FITUR_ANGKA]
        for kol in FITUR_KATEGORI:
            vektor.extend(1.0 if baris[kol] == val else 0.0 for val in pilihan_kategori[kol])
        X.append(vektor)

    return X, nama_fitur, pilihan_kategori


def bagi_data_berstrata(X, y, porsi_uji=0.2, seed=SEED):
    """Split data latih & uji dengan menjaga proporsi setiap kelas."""
    rng = random.Random(seed)
    indeks_per_kelas = {}
    for idx, label in enumerate(y):
        indeks_per_kelas.setdefault(label, []).append(idx)

    idx_latih, idx_uji = [], []
    for label, daftar_idx in indeks_per_kelas.items():
        rng.shuffle(daftar_idx)
        jumlah_uji = max(1, int(len(daftar_idx) * porsi_uji))
        idx_uji.extend(daftar_idx[:jumlah_uji])
        idx_latih.extend(daftar_idx[jumlah_uji:])

    rng.shuffle(idx_latih)
    rng.shuffle(idx_uji)
    return (
        [X[i] for i in idx_latih],
        [X[i] for i in idx_uji],
        [y[i] for i in idx_latih],
        [y[i] for i in idx_uji],
    )


# 2. ALGORITMA RANDOM FOREST (GINI IMPURITY + BAGGING + MAJORITY VOTING)
def gini_impurity(jumlah_kelas):
    """Rumus Gini Impurity: G = 1 - sum(p_i^2)."""
    total = sum(jumlah_kelas.values())
    if total == 0:
        return 0.0
    return 1.0 - sum((jml / total) ** 2 for jml in jumlah_kelas.values())


def buat_pohon(X, y, indeks_sampel, bobot_kelas, rng, depth=0, max_depth=MAX_DEPTH):
    """Bangun satu Decision Tree secara rekursif berdasarkan Gini Gain terbesar."""
    jumlah_kelas = {}
    for i in indeks_sampel:
        k = y[i]
        jumlah_kelas[k] = jumlah_kelas.get(k, 0.0) + bobot_kelas[k]

    kelas_mayoritas = max(jumlah_kelas, key=lambda k: jumlah_kelas[k])
    total_bobot = sum(jumlah_kelas.values())
    gini_induk = gini_impurity(jumlah_kelas)

    # Kondisi berhenti: kedalaman maksimum, data sudah murni, atau sampel < 2
    if depth >= max_depth or gini_induk == 0.0 or len(indeks_sampel) < 2:
        return {"kelas": kelas_mayoritas}, {}

    # Random Subspace: pilih sqrt(p) fitur secara acak
    n_fitur = len(X[0])
    fitur_acak = rng.sample(range(n_fitur), k=max(1, int(math.sqrt(n_fitur))))

    split_terbaik = None  # (gain, fitur_idx, ambang)
    for f_idx in fitur_acak:
        urutan = sorted((X[i][f_idx], y[i]) for i in indeks_sampel)
        kiri = {}
        bobot_kiri = 0.0

        for pos in range(len(urutan) - 1):
            nilai, kelas = urutan[pos]
            bobot = bobot_kelas[kelas]
            kiri[kelas] = kiri.get(kelas, 0.0) + bobot
            bobot_kiri += bobot

            nilai_berikut = urutan[pos + 1][0]
            if nilai == nilai_berikut:
                continue

            kanan = {k: jumlah_kelas[k] - kiri.get(k, 0.0) for k in jumlah_kelas}
            bobot_kanan = total_bobot - bobot_kiri
            gini_anak = (
                (bobot_kiri / total_bobot) * gini_impurity(kiri)
                + (bobot_kanan / total_bobot) * gini_impurity(kanan)
            )
            gain = (gini_induk - gini_anak) * total_bobot

            if split_terbaik is None or gain > split_terbaik[0]:
                split_terbaik = (gain, f_idx, (nilai + nilai_berikut) / 2.0)

    if split_terbaik is None or split_terbaik[0] <= 0.0:
        return {"kelas": kelas_mayoritas}, {}

    gain, f_terpilih, ambang = split_terbaik
    sampel_kiri = [i for i in indeks_sampel if X[i][f_terpilih] <= ambang]
    sampel_kanan = [i for i in indeks_sampel if X[i][f_terpilih] > ambang]

    kiri_node, imp_kiri = buat_pohon(X, y, sampel_kiri, bobot_kelas, rng, depth + 1, max_depth)
    kanan_node, imp_kanan = buat_pohon(X, y, sampel_kanan, bobot_kelas, rng, depth + 1, max_depth)

    importance = {f_terpilih: gain}
    for d in (imp_kiri, imp_kanan):
        for k, v in d.items():
            importance[k] = importance.get(k, 0.0) + v

    return {
        "fitur": f_terpilih,
        "ambang": ambang,
        "kiri": kiri_node,
        "kanan": kanan_node,
    }, importance


def latih_random_forest(X, y, jumlah_pohon=JUMLAH_POHON, max_depth=MAX_DEPTH, seed=SEED):
    """Latih ensemble Random Forest dengan Bootstrap Sampling & Class Weight Balanced."""
    rng = random.Random(seed)
    n_data = len(y)
    frekuensi = {k: y.count(k) for k in set(y)}
    bobot_kelas = {k: n_data / (len(frekuensi) * jml) for k, jml in frekuensi.items()}

    hutan = []
    imp_total = [0.0] * len(X[0])

    for _ in range(jumlah_pohon):
        indeks_bootstrap = [rng.randrange(n_data) for _ in range(n_data)]
        pohon, imp = buat_pohon(X, y, indeks_bootstrap, bobot_kelas, rng, max_depth=max_depth)
        hutan.append(pohon)

        total_imp = sum(imp.values())
        if total_imp > 0:
            for f_idx, val in imp.items():
                imp_total[f_idx] += val / total_imp

    total_norm = sum(imp_total)
    if total_norm > 0:
        imp_total = [v / total_norm for v in imp_total]

    return hutan, imp_total


def prediksi_satu_pohon(pohon, baris):
    while "kelas" not in pohon:
        cabang = "kiri" if baris[pohon["fitur"]] <= pohon["ambang"] else "kanan"
        pohon = pohon[cabang]
    return pohon["kelas"]


def prediksi_forest(hutan, X):
    """Majority Voting dari seluruh pohon di dalam Random Forest."""
    hasil = []
    for baris in X:
        suara = {}
        for pohon in hutan:
            kelas = prediksi_satu_pohon(pohon, baris)
            suara[kelas] = suara.get(kelas, 0) + 1
        hasil.append(max(suara, key=lambda k: suara[k]))
    return hasil


# ==============================================================================
# 3. EVALUASI MODEL & STATISTIK HISTORIS + LOOKUP PJ
# ==============================================================================
def cetak_evaluasi(y_asli, y_pred):
    kelas_unik = sorted(set(y_asli) | set(y_pred))
    akurasi = sum(a == p for a, p in zip(y_asli, y_pred)) / len(y_asli)
    print(f"\nAkurasi Model (Test Set): {akurasi * 100:.2f}%\n")

    print(f"{'Kelas':24} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>8}")
    for k in kelas_unik:
        tp = sum(a == k and p == k for a, p in zip(y_asli, y_pred))
        pred_k = sum(p == k for p in y_pred)
        asli_k = sum(a == k for a in y_asli)
        prec = tp / pred_k if pred_k else 0.0
        rec = tp / asli_k if asli_k else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        print(f"{LABEL_NAMA.get(k, str(k)):24} {prec:10.4f} {rec:10.4f} {f1:10.4f} {asli_k:8}")

    print("\nConfusion Matrix (Baris = Aktual, Kolom = Prediksi):")
    print("Aktual \\ Prediksi | " + " | ".join(f"{k:>4}" for k in kelas_unik))
    for aktual in kelas_unik:
        baris = [
            f"{sum(a == aktual and p == tebak for a, p in zip(y_asli, y_pred)):>4}"
            for tebak in kelas_unik
        ]
        print(f"{aktual:17} | " + " | ".join(baris))


def hitung_rekap_jam_kosong(data):
    """Rekap statistik deskriptif historis persentase ruangan berstatus Tersedia."""
    grup = {}
    for baris in data:
        kunci = (baris["id_ruangan"], int(baris["hari_angka"]), baris["hari_nama"], int(baris["jam"]))
        total, kosong = grup.get(kunci, (0, 0))
        grup[kunci] = (total + 1, kosong + (1 if int(baris["status_label"]) == 0 else 0))

    return {
        kunci: round((kosong / total) * 100, 1)
        for kunci, (total, kosong) in grup.items()
    }


def cek_status_dan_pj(
    hutan, pilihan_kategori, rekap_historis, metadata_pj,
    id_ruangan, hari_angka, hari_nama, jam, menit, id_matkul, jumlah_scan, durasi_menit
):
    """Klasifikasikan kondisi ruangan saat ini dan tampilkan kontak PJ terkait."""
    vektor = [float(hari_angka), float(jam), float(menit), float(jumlah_scan), float(durasi_menit)]
    nilai_kat = {"id_ruangan": id_ruangan, "id_matkul": id_matkul}
    for kol in FITUR_KATEGORI:
        vektor.extend(1.0 if nilai_kat[kol] == val else 0.0 for val in pilihan_kategori[kol])

    status_pred = prediksi_forest(hutan, [vektor])[0]
    pct_kosong = rekap_historis.get((id_ruangan, hari_angka, hari_nama, jam), 0.0)

    print(f"\n--- STATUS RUANGAN {id_ruangan} ({hari_nama}, {jam:02d}:{menit:02d}) ---")
    print(f"Klasifikasi Random Forest : {LABEL_NAMA[status_pred]}")
    print(f"Historis Minggu 1-10      : {pct_kosong}% tercatat kosong pada jam ini")

    if id_matkul != "NONE":
        print("Kontak PJ Mata Kuliah untuk Konfirmasi:")
        for pj in metadata_pj:
            if pj["id_matkul"] == id_matkul:
                print(f"  - {pj['nama_pj']} ({pj['peran_pj']}): {pj['no_telp_dummy']}")


# ==============================================================================
# 4. PROGRAM UTAMA
# ==============================================================================
def main():
    data = baca_csv("classroom_occupancy_dataset.csv")
    metadata_pj = baca_csv("pj_matkul_metadata.csv")

    X, nama_fitur, pilihan_kategori = encode_fitur(data)
    y = [int(baris["status_label"]) for baris in data]

    X_train, X_test, y_train, y_test = bagi_data_berstrata(X, y)

    print(f"Total dataset: {len(data)} baris | Melatih {JUMLAH_POHON} pohon (max_depth={MAX_DEPTH})...")
    hutan, importance = latih_random_forest(X_train, y_train)
    y_pred = prediksi_forest(hutan, X_test)

    cetak_evaluasi(y_test, y_pred)

    print("\nTop 5 Fitur Paling Berpengaruh:")
    for idx in sorted(range(len(nama_fitur)), key=lambda i: importance[i], reverse=True)[:5]:
        print(f"  - {nama_fitur[idx]:25}: {importance[idx]:.4f}")

    rekap_historis = hitung_rekap_jam_kosong(data)
    cek_status_dan_pj(
        hutan, pilihan_kategori, rekap_historis, metadata_pj,
        id_ruangan="R101", hari_angka=2, hari_nama="Rabu",
        jam=13, menit=30, id_matkul="MK01", jumlah_scan=0, durasi_menit=0,
    )


if __name__ == "__main__":
    main()