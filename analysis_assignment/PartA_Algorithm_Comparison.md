# Part A: Deep RL Algorithm Comparison

*Berdasarkan `lab5_1_classic_control/train.py`. Angka lengkap ada di
`lab5_1_classic_control/results.json`.*

## 1-2. Learning Curves & Analisis

CartPole-v1, 50.000 langkah training, diulang dengan **5 seed**. Tiap model
dievaluasi 20 episode dengan aksi deterministik. Std dihitung antar seed.

| Algoritma | Rata-rata | Std | Terendah | Tertinggi |
|---|---|---|---|---|
| DQN | 132.5 | 72.7 | 32.4 | 239.7 |
| PPO | **500.0** | 0.0 | 500.0 | 500.0 |

Grafik: `lab5_1_classic_control/dqn_vs_ppo.png`

PPO mencapai skor maksimum (500) di semua seed. DQN jauh lebih rendah dan
hasilnya sangat bergantung pada seed: yang terbaik tujuh kali lipat yang
terburuk. Karena itu satu kali training tidak cukup untuk menilai DQN. Versi
awal laporan ini memakai satu seed saja dan mencatat DQN 377.9.

Catatan: DQN dan PPO dipakai dengan pengaturan di `train.py`, tanpa pencarian
hyperparameter. Hasil ini berlaku untuk pengaturan dan anggaran langkah
tersebut, bukan bukti bahwa DQN tidak bisa menyelesaikan CartPole.

## 3. Kenapa Ini Terjadi: Analisis Algoritmik

Berikut penjelasan dari teori yang cocok dengan hasil di atas. Eksperimen ini
tidak menguji tiap penyebab secara terpisah.

- **On-policy vs off-policy**: PPO belajar dari data kebijakan saat ini. DQN
  belajar dari replay buffer berisi campuran pengalaman lama dan baru.
  Gabungan off-policy, bootstrapping, dan jaringan saraf dikenal bisa membuat
  training tidak stabil.
- **Waktu pemanasan**: DQN perlu mengisi replay buffer dan menurunkan epsilon
  dulu. Di grafik, kurvanya nyaris datar sampai sekitar 24.000 langkah.
- **Clipped objective**: PPO membatasi seberapa jauh kebijakan berubah di tiap
  update, sehingga kenaikannya lebih mulus.

## 4. Eksperimen Gamma (γ = 0.9 vs γ = 0.99)

| γ (PPO) | Rata-rata | Std | Terendah | Tertinggi |
|---|---|---|---|---|
| 0.99 | **500.0** | 0.0 | 500.0 | 500.0 |
| 0.90 | 290.0 | 113.3 | 183.1 | 466.9 |

Grafik: `lab5_1_classic_control/gamma_ablation.png`

Seed terbaik γ = 0.9 (466.9) masih di bawah seed terburuk γ = 0.99 (500), jadi
perbedaannya jelas. Dengan γ = 0.9, reward 10 langkah ke depan tinggal 35%
nilainya (0.9^10), dan jangkauan efektifnya sekitar 1/(1-γ) = 10 langkah.
Dengan γ = 0.99 nilainya masih 90% dan jangkauannya sekitar 100 langkah. Agent
dengan γ kecil kurang menghargai kesalahan yang akibatnya baru terasa nanti,
misalnya kereta yang pelan-pelan bergeser ke tepi.

## 5. Eksperimen Eksplorasi (ε_end = 0.01 vs 0.10)

| ε_end (DQN) | Rata-rata | Std | Terendah | Tertinggi |
|---|---|---|---|---|
| 0.01 | 121.3 | 89.4 | 31.9 | 251.4 |
| 0.10 | 181.4 | 84.0 | 77.8 | 270.5 |

Grafik: `lab5_1_classic_control/epsilon_ablation.png`

Rata-rata ε_end = 0.10 lebih tinggi, tetapi selisihnya (60) lebih kecil dari
sebaran antar seed (84 sampai 89). **Eksperimen ini belum bisa menyimpulkan
mana yang lebih baik.** Perlu lebih banyak seed atau training lebih lama.

Epsilon hanya berlaku saat training. Saat evaluasi aksinya deterministik, jadi
yang dibandingkan adalah pengaruh eksplorasi terhadap kualitas belajar, bukan
pengaruh aksi acak saat diuji.

## 6. Refleksi — Pilihan Algoritma untuk Robotic Manipulation

*(Bagian ini opini teknis yang bisa kamu kembangkan sendiri berdasarkan data
di atas. Panduan: robotic manipulation biasanya punya action space kontinu
[posisi sendi, torsi] — DQN otomatis tereliminasi karena hanya mendukung
aksi diskrit. Pilihan realistis ada di antara PPO (stabil, general-purpose,
tapi kurang sample-efficient) vs SAC (sample-efficient, cocok kontrol
kontinu, tapi butuh tuning entropy coefficient lebih hati-hati). Faktor
penentu: berapa mahal satu interaksi nyata dengan robot fisik? Kalau sangat
mahal, sample efficiency SAC jadi prioritas.)*
