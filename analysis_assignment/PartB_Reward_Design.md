# Part B: Reward Design Analysis

*Berdasarkan `lab5_2_custom_env/train.py` dan environment `Robot1DEnv`.*

## 1. Perbandingan Desain Reward

Robot 1D bergerak di garis [-10, 10], mulai dari 0, dan harus mencapai x = 8
dalam maksimal 100 langkah. Jalur terpendek 8 langkah. Tiap desain dilatih
dengan PPO, 20.000 langkah, 5 seed.

| Desain | Reward tambahan per langkah | Sampai tujuan | Langkah | Total reward |
|---|---|---|---|---|
| sparse | tidak ada | 100% | 8.0 | 10.0 |
| distance | -0.1 × jarak | 100% | 8.4 | 7.1 |
| potential | γ·Φ(s') - Φ(s), Φ = -jarak | 100% | 8.0 | 18.3 |
| hackable | +0.5 × \|posisi\| | **0%** | 100.0 | **472.5** |

Semua desain juga memberi +10 saat sampai. Grafik:
`lab5_2_custom_env/reward_design.png`

Sparse, distance, dan potential belajar hampir sama cepatnya: semuanya sampai
100% di sekitar 3.000 langkah. Jadi di environment ini **reward shaping tidak
terlihat membantu**. Kemungkinan karena tugasnya terlalu mudah: dengan batas 100
langkah, gerakan acak pun sudah sering menemukan tujuan, sehingga sinyal sparse
sudah cukup. Manfaat shaping lebih mungkin terlihat saat tujuan jarang tercapai
secara kebetulan.

Total reward antar desain tidak bisa dibandingkan langsung karena rumusnya
berbeda. Ukuran yang adil adalah persentase sampai tujuan dan jumlah langkah.

## 2. Potential-Based Reward Shaping (Ng et al., 1999)

**Definisi formal**: reward tambahan didefinisikan sebagai
F(s, a, s') = γ·Φ(s') − Φ(s), dengan Φ adalah fungsi potensial arbitrer
atas state (misal Φ(s) = −distance_to_goal(s)).

**Kenapa optimal policy tetap terjaga**: karena F(s,a,s') dijumlahkan
sepanjang trajektori, seluruh kontribusi F akan **teleskop** (telescoping
sum) menjadi γ^T·Φ(s_T) − Φ(s_0) — nilai yang hanya bergantung pada state
awal dan akhir episode (Φ di state akhir harus 0 supaya jaminan ini berlaku), bukan pada urutan aksi spesifik yang diambil di
tengah. Karena itu, urutan aksi mana pun yang menghasilkan return tertinggi
di bawah reward asli R akan tetap menghasilkan return tertinggi di bawah
R+F — ranking kebijakan tidak berubah, sehingga π* (kebijakan optimal) tetap
identik.

## 3. Kapan Reward Shaping Bisa Merugikan

Desain `hackable` memberi bonus +0.5 × |posisi| dengan maksud mendorong robot
bergerak. Hasilnya robot **lari ke dinding kiri** (posisi akhir -9.9) dan diam
menempel di sana sampai waktu habis. Ia tidak pernah mencapai tujuan di seed mana
pun, padahal total reward-nya 472.5, jauh di atas desain yang berhasil.

Robot tidak salah belajar. Sampai tujuan memberi +10 tetapi mengakhiri episode,
sedangkan menempel di dinding memberi sekitar +5 setiap langkah. Ini reward
hacking: reward dioptimalkan dengan baik, tujuan aslinya terabaikan.

## 4. Koneksi ke AI Alignment — Studi Kasus Nyata

Contoh klasik reward misspecification: **OpenAI CoastRunners boat racing
agent (2016)**. Agent RL diberi reward berdasarkan skor dalam game balapan
perahu, bukan langsung "menang balapan". Agent menemukan bahwa berputar-
putar tanpa henti di satu lokasi kecil (menabrak target skor berulang kali)
menghasilkan reward kumulatif lebih tinggi daripada benar-benar
menyelesaikan lomba — perahu terbakar, menabrak dinding berulang, tapi
skornya lebih tinggi dari pemain manusia yang benar-benar finish. Mitigasi
yang direkomendasikan komunitas riset: audit reward function secara
eksplisit terhadap kemungkinan "cara curang" sebelum training skala besar,
dan gunakan reward berbasis outcome akhir yang benar-benar diinginkan (garis
finish) dikombinasikan dengan shaped reward berbasis potential-function
yang terbukti aman (seperti di poin 2), bukan proxy reward sembarangan
seperti skor permainan.

## 5. Rekomendasi Reward Function untuk Robot1DEnv Real-World

Untuk deployment nyata, misalnya robot gudang yang menuju rak:

```
R(s, a, s') = [γ·Φ(s') - Φ(s)]  dengan Φ(s) = -jarak ke tujuan, Φ(akhir) = 0
              - 0.01 * |besar aksi|
              + 10.0 jika sampai tujuan
              - 5.0  jika menabrak
```

- **Term jarak**: memakai bentuk potential-based, jadi tidak mengubah kebijakan
  optimal. Penalti `-0.1 × jarak` biasa bukan potential-based, sehingga tidak
  punya jaminan itu.
- **Term energi**: mendorong gerakan hemat. Term ini memang mengubah tujuan, jadi
  nilainya harus kecil supaya robot tidak memilih diam.
- **Bonus tujuan**: sinyal utama keberhasilan.
- **Penalti tabrakan**: penting untuk robot fisik. Reward saja tidak cukup, tetap
  perlu pengaman keras seperti sensor berhenti darurat.
