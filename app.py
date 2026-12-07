"""Rute Cerdas Semarang - Sistem Cerdas: metode Knowledge Based (searching).

Basis pengetahuan: lokasi (koordinat GPS) dan jalan yang menghubungkan antar lokasi.
Jarak tiap jalan diambil dari data jalan nyata (OSRM / OpenStreetMap). Agen mencari
rute dengan BFS, DFS, UCS, Greedy, atau A*, lalu rutenya digambar mengikuti jalan
asli di atas peta.

Jalankan: python -m streamlit run app.py
"""
import heapq
import math
from collections import deque

import folium
import requests
import streamlit as st
from streamlit_folium import st_folium

# ===== Basis pengetahuan =====
# Koordinat (lintang, bujur). Perkiraan titik pusat tiap lokasi: cocokkan dengan
# Google Maps (klik kanan lokasi, salin angka koordinat) lalu ganti bila perlu.
KOORDINAT = {
    "Kampus UPGRIS": (-6.9979, 110.4338),
    "Simpang Lima": (-6.9904, 110.4229),
    "Tugu Muda": (-6.9841, 110.4097),
    "Lawang Sewu": (-6.9840, 110.4104),
    "Pasar Johar": (-6.9724, 110.4251),
    "Kota Lama": (-6.9678, 110.4284),
    "Stasiun Tawang": (-6.9639, 110.4343),
    "Pelabuhan Tanjung Emas": (-6.9512, 110.4222),
    "Terminal Terboyo": (-6.9618, 110.4604),
    "Bandara Ahmad Yani": (-6.9714, 110.3742),
    "Sam Poo Kong": (-7.0054, 110.3986),
    "Paragon Mall": (-6.9893, 110.4250),
    "Pedurungan": (-7.0030, 110.4740),
    "Gombel": (-7.0350, 110.4290),
    "Banyumanik": (-7.0670, 110.4300),
    "Undip Tembalang": (-7.0500, 110.4388),
}
# Jalan yang menghubungkan dua lokasi (dua arah).
JALAN = [
    ("Kampus UPGRIS", "Simpang Lima"), ("Kampus UPGRIS", "Gombel"),
    ("Kampus UPGRIS", "Sam Poo Kong"), ("Kampus UPGRIS", "Pedurungan"),
    ("Simpang Lima", "Tugu Muda"), ("Simpang Lima", "Paragon Mall"),
    ("Simpang Lima", "Pedurungan"), ("Simpang Lima", "Pasar Johar"),
    ("Tugu Muda", "Lawang Sewu"), ("Tugu Muda", "Sam Poo Kong"),
    ("Tugu Muda", "Bandara Ahmad Yani"), ("Tugu Muda", "Paragon Mall"),
    ("Lawang Sewu", "Pasar Johar"), ("Lawang Sewu", "Kota Lama"),
    ("Pasar Johar", "Kota Lama"), ("Kota Lama", "Stasiun Tawang"),
    ("Stasiun Tawang", "Pelabuhan Tanjung Emas"), ("Stasiun Tawang", "Terminal Terboyo"),
    ("Terminal Terboyo", "Pelabuhan Tanjung Emas"), ("Terminal Terboyo", "Pedurungan"),
    ("Gombel", "Banyumanik"), ("Gombel", "Undip Tembalang"),
    ("Pedurungan", "Undip Tembalang"), ("Sam Poo Kong", "Bandara Ahmad Yani"),
]
PUSAT_KOTA = {"Simpang Lima", "Tugu Muda", "Lawang Sewu", "Pasar Johar",
              "Kota Lama", "Paragon Mall", "Stasiun Tawang"}
MODA = {"Motor (35 km/jam)": 35.0, "Mobil (30 km/jam)": 30.0, "Jalan kaki (5 km/jam)": 5.0}
LALU_LINTAS = {"Normal": 1.0, "Padat": 1.4, "Macet": 1.9}
METODE = {
    "A* (disarankan)": "astar", "UCS": "ucs", "Greedy": "greedy",
    "BFS": "bfs", "DFS": "dfs",
}
OSRM = "https://router.project-osrm.org"


def lurus(a, b):
    """Jarak garis lurus (km) antar dua lokasi, rumus haversine."""
    (la1, lo1), (la2, lo2) = KOORDINAT[a], KOORDINAT[b]
    p1, p2 = math.radians(la1), math.radians(la2)
    dp, dl = p2 - p1, math.radians(lo2 - lo1)
    x = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(x))


# ===== Data jalan nyata (OSRM) =====
@st.cache_data(ttl=86400, show_spinner=False)
def ambil_jarak_jalan():
    """Jarak mengemudi (km) antar semua lokasi dari OSRM. Mengembalikan (matriks, sumber)."""
    nama = list(KOORDINAT)
    koor = ";".join(f"{KOORDINAT[n][1]},{KOORDINAT[n][0]}" for n in nama)
    try:
        r = requests.get(f"{OSRM}/table/v1/driving/{koor}",
                         params={"annotations": "distance"}, timeout=12)
        r.raise_for_status()
        mat = r.json()["distances"]
        hasil = {}
        for i, a in enumerate(nama):
            for j, b in enumerate(nama):
                if i != j and mat[i][j] is not None:
                    # jalan nyata tidak mungkin lebih pendek dari garis lurus
                    hasil[(a, b)] = max(mat[i][j] / 1000.0, lurus(a, b))
        if all((a, b) in hasil for a, b in JALAN):
            return hasil, "OSRM (data jalan OpenStreetMap)"
    except Exception:
        pass
    # cadangan bila OSRM tidak bisa dihubungi: perkiraan dari garis lurus
    hasil = {(a, b): lurus(a, b) * 1.35 for a in nama for b in nama if a != b}
    return hasil, "perkiraan (OSRM tidak terjangkau)"


@st.cache_data(ttl=86400, show_spinner=False)
def ambil_geometri(titik):
    """Garis rute mengikuti jalan asli lewat urutan titik. None bila gagal."""
    koor = ";".join(f"{KOORDINAT[n][1]},{KOORDINAT[n][0]}" for n in titik)
    try:
        r = requests.get(f"{OSRM}/route/v1/driving/{koor}",
                         params={"overview": "full", "geometries": "geojson"}, timeout=12)
        r.raise_for_status()
        garis = r.json()["routes"][0]["geometry"]["coordinates"]
        return [(lat, lon) for lon, lat in garis]
    except Exception:
        return None


# ===== Graf dan pencarian =====
def bangun_graf(jarak, kecepatan, faktor, dasar):
    """Graf tetangga: node -> [(tetangga, biaya, km, menit)]. Biaya = km atau menit."""
    graf = {k: [] for k in KOORDINAT}
    for a, b in JALAN:
        km = jarak[(a, b)]
        f = faktor if (a in PUSAT_KOTA or b in PUSAT_KOTA) else 1.0
        menit = km / kecepatan * 60 * f
        biaya = km if dasar == "Jarak terpendek" else menit
        graf[a].append((b, biaya, km, menit))
        graf[b].append((a, biaya, km, menit))
    return graf


def cari(metode, graf, h, asal, tujuan, hindari=frozenset()):
    """Mengembalikan (rute, biaya, urutan_simpul_diperiksa); rute None bila tidak ada."""
    prio = {
        "ucs": lambda g, n: g,
        "greedy": lambda g, n: h(n),
        "astar": lambda g, n: g + h(n),
    }.get(metode)
    induk, diperiksa, urutan = {}, set(), []
    terlihat, terbaik, seq = {asal}, {asal: 0.0}, 0
    if metode == "bfs":
        antrean = deque([(asal, 0.0, None)])
    elif metode == "dfs":
        antrean = [(asal, 0.0, None)]
    else:
        antrean = [(prio(0.0, asal), seq, asal, 0.0, None)]

    while antrean:
        if metode == "bfs":
            n, g, p = antrean.popleft()
        elif metode == "dfs":
            n, g, p = antrean.pop()
        else:
            _, _, n, g, p = heapq.heappop(antrean)
        if n in diperiksa:
            continue
        diperiksa.add(n)
        induk[n] = p
        urutan.append(n)
        if n == tujuan:
            rute = []
            while n is not None:
                rute.append(n)
                n = induk[n]
            return rute[::-1], g, urutan
        for t, w, _, _ in graf[n]:
            if t in diperiksa or t in hindari:
                continue
            g2 = g + w
            if metode in ("ucs", "astar"):
                if t in terbaik and terbaik[t] <= g2:
                    continue
                terbaik[t] = g2
                seq += 1
                heapq.heappush(antrean, (prio(g2, t), seq, t, g2, n))
            elif metode == "greedy":
                if t in terlihat:
                    continue
                terlihat.add(t)
                seq += 1
                heapq.heappush(antrean, (prio(g2, t), seq, t, g2, n))
            elif metode == "bfs":
                if t in terlihat:
                    continue
                terlihat.add(t)
                antrean.append((t, g2, n))
            else:
                antrean.append((t, g2, n))
    return None, None, urutan


def ringkas(rute, graf):
    """Total km dan menit sepanjang rute."""
    km = menit = 0.0
    for a, b in zip(rute, rute[1:]):
        _, _, k, m = next(e for e in graf[a] if e[0] == b)
        km += k
        menit += m
    return km, menit


# ===== Peta =====
def gambar_peta(rute, geometri):
    tengah = [sum(v[0] for v in KOORDINAT.values()) / len(KOORDINAT),
              sum(v[1] for v in KOORDINAT.values()) / len(KOORDINAT)]
    m = folium.Map(location=tengah, zoom_start=12, tiles="OpenStreetMap", control_scale=True)
    for nama, pos in KOORDINAT.items():
        if nama not in rute:
            folium.CircleMarker(pos, radius=5, color="#6b7c88", weight=2, fill=True,
                                fill_color="#ffffff", fill_opacity=1, tooltip=nama).add_to(m)
    garis = geometri or [KOORDINAT[n] for n in rute]
    folium.PolyLine(garis, color="#16a34a", weight=6, opacity=0.9).add_to(m)
    for i, nama in enumerate(rute):
        if i == 0:
            ikon = folium.Icon(color="blue", icon="play", prefix="fa")
        elif i == len(rute) - 1:
            ikon = folium.Icon(color="red", icon="flag", prefix="fa")
        else:
            folium.CircleMarker(KOORDINAT[nama], radius=7, color="#16a34a", fill=True,
                                fill_color="#16a34a", fill_opacity=1,
                                tooltip=f"{i}. {nama}").add_to(m)
            continue
        folium.Marker(KOORDINAT[nama], icon=ikon, tooltip=nama,
                      popup=("Asal: " if i == 0 else "Tujuan: ") + nama).add_to(m)
    m.fit_bounds([[min(p[0] for p in garis), min(p[1] for p in garis)],
                  [max(p[0] for p in garis), max(p[1] for p in garis)]], padding=(30, 30))
    return m


def tautan_google_maps(rute):
    def s(n):
        return f"{KOORDINAT[n][0]},{KOORDINAT[n][1]}"
    url = f"https://www.google.com/maps/dir/?api=1&origin={s(rute[0])}&destination={s(rute[-1])}&travelmode=driving"
    if len(rute) > 2:
        url += "&waypoints=" + "|".join(s(n) for n in rute[1:-1])
    return url


# ===== Tampilan =====
st.set_page_config(page_title="Rute Cerdas Semarang", page_icon="🗺️", layout="wide")
st.title("Rute Cerdas Semarang")
st.caption("Sistem Cerdas: agen berbasis pengetahuan yang mencari rute di jalan Semarang.")

kiri, kanan = st.columns([1, 2], gap="large")

with kiri:
    with st.form("form"):
        lokasi = list(KOORDINAT)
        asal = st.selectbox("Lokasi asal", lokasi, index=lokasi.index("Bandara Ahmad Yani"))
        tujuan = st.selectbox("Lokasi tujuan", lokasi, index=lokasi.index("Undip Tembalang"))
        nama_metode = st.radio("Metode pencarian", list(METODE), horizontal=True)
        dasar = st.radio("Cari berdasarkan", ["Jarak terpendek", "Waktu tercepat"], horizontal=True)
        moda = st.radio("Moda transportasi", list(MODA))
        lalin = st.radio("Kondisi lalu lintas", list(LALU_LINTAS), horizontal=True,
                         help="Memperlambat jalan di pusat kota, sehingga rute bisa berubah.")
        hindari = st.multiselect("Hindari lokasi", [l for l in lokasi])
        kirim = st.form_submit_button("Cari Rute", type="primary")

with kanan:
    if not kirim:
        st.info("Pilih asal, tujuan, dan opsi di sebelah kiri, lalu klik **Cari Rute**.")
    elif asal == tujuan:
        st.warning("Lokasi asal dan tujuan sama. Pilih lokasi yang berbeda.")
    elif asal in hindari or tujuan in hindari:
        st.warning("Lokasi asal atau tujuan tidak boleh ada di daftar yang dihindari.")
    else:
        with st.spinner("Mengambil data jalan..."):
            jarak, sumber = ambil_jarak_jalan()
        kec, faktor = MODA[moda], LALU_LINTAS[lalin]
        graf = bangun_graf(jarak, kec, faktor, dasar)
        h = (lambda n: lurus(n, tujuan)) if dasar == "Jarak terpendek" \
            else (lambda n: lurus(n, tujuan) / kec * 60)
        rute, _, urutan = cari(METODE[nama_metode], graf, h, asal, tujuan, frozenset(hindari))

        if rute is None:
            st.error("Tidak ada rute yang menghubungkan kedua lokasi tanpa melewati lokasi yang dihindari.")
        else:
            km, menit = ringkas(rute, graf)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Jarak", f"{km:.1f} km")
            c2.metric("Waktu tempuh", f"{menit:.0f} menit")
            c3.metric("Jumlah ruas", len(rute) - 1)
            c4.metric("Simpul diperiksa", len(urutan))
            st.success("Rute: " + " → ".join(rute))
            geometri = ambil_geometri(tuple(rute))
            st_folium(gambar_peta(rute, geometri), height=520, use_container_width=True,
                      returned_objects=[])
            st.link_button("Buka rute ini di Google Maps", tautan_google_maps(rute))
            st.caption(f"Jarak antar lokasi: {sumber}. "
                       + ("Garis rute mengikuti jalan asli." if geometri
                          else "Garis rute berupa garis lurus antar lokasi (data jalan tidak terjangkau)."))

            st.subheader("Perbandingan semua metode")
            opt = cari("ucs", graf, h, asal, tujuan, frozenset(hindari))[1]
            baris = []
            for label, k in METODE.items():
                r, biaya, u = cari(k, graf, h, asal, tujuan, frozenset(hindari))
                if r is None:
                    continue
                kk, mm = ringkas(r, graf)
                baris.append({
                    "Metode": label.replace(" (disarankan)", ""),
                    "Simpul diperiksa": len(u),
                    "Jarak (km)": round(kk, 1),
                    "Waktu (menit)": round(mm),
                    "Optimal": "Ya" if abs(biaya - opt) < 1e-9 else "Tidak",
                    "Rute": " → ".join(r),
                })
            st.dataframe(baris, hide_index=True, width="stretch")
