# 🤖 Modul 5: Deep Reinforcement Learning & Agentic AI

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-RL-27ae60)
![Groq](https://img.shields.io/badge/LLM-Groq-f55036)
![n8n](https://img.shields.io/badge/Workflow-n8n-EA4B71?logo=n8n&logoColor=white)

Enam lab dan satu capstone tentang AI yang **bertindak**: agent yang belajar dari reward, lalu agent LLM yang memakai tool dengan pengaman.

> Robot di bawah ini mendapat reward 47 kali lebih besar daripada robot yang berhasil, padahal tidak pernah sampai tujuan. Itulah reward hacking.

![Pengaruh desain reward](lab5_2_custom_env/reward_design.png)

## 📊 Hasil

| Lab | Yang dikerjakan | Hasil |
|---|---|---|
| 5.1 | DQN vs PPO di CartPole, 5 seed | PPO **500,0** di semua seed, DQN 132,5 (32 sampai 240) |
| 5.2 | Empat desain reward untuk robot 1D, 5 seed | Tiga desain 100% sampai tujuan, satu desain 0% karena reward hacking |
| 5.3 | Agent LLM dengan tool yang dibatasi | 8 dari 8 tes pengaman lolos |
| 5.4 | PPO dengan TorchRL | Dari 8,9 menjadi **500 langkah** per episode |
| 5.5 | Workflow n8n: ringkasan, sentimen, loop | Kedua alur berjalan dengan server LLM tiruan |
| 5.6 | Drone melayang di simulator PyBullet | Terbang 8 detik penuh, tapi naik-turun di 1,1 sampai 1,36 m (target 1 m) |
| Capstone | Agent analis dokumen | Pencarian semantik menemukan dokumen yang benar di **8 dari 9** pertanyaan (kata kunci 6 dari 9). Agent: 3 dari 4 tugas berhasil (model LLM lama) |

<p>
  <img src="lab5_1_classic_control/dqn_vs_ppo.png" width="49%">
  <img src="lab5_6_drone_rl/hover_eval.png" width="49%">
</p>

### Yang dipelajari

- **Satu kali training tidak cukup.** Hasil DQN terbaik tujuh kali lipat yang terburuk, hanya karena seed berbeda.
- **Agent mengoptimalkan reward, bukan niat kita.** Bonus yang terlihat wajar membuat robot lari ke arah berlawanan.
- **Bentuk reward menentukan ketelitian.** Reward drone memakai `2 - jarak⁴`, yang nyaris datar di dekat target. Meleset 23 cm hanya mengurangi reward sekitar 0,1%.
- **Pengaman harus ada di kode.** Instruksi di prompt bisa diabaikan model, sedangkan tool yang tidak ada tidak bisa dipanggil.

## 🧠 Agent Lab 5.3

```mermaid
flowchart LR
    U[Tugas] --> L[LLM memilih tool]
    L --> W{Ada di daftar tool?}
    W -- tidak --> O
    W -- ya --> T[Jalankan dengan batas waktu]
    T --> O[Hasil ditandai sebagai data] --> L
    L --> F[Jawaban akhir]
```

Kalkulatornya tanpa `eval`, akses file hanya di satu folder kerja, file tersembunyi ditolak, dan agent berhenti jika mengulang aksi yang sama.

## 🚀 Cara menjalankan

```bash
git clone https://github.com/hersanda-cyb/ML-5.git
cd ML-5
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

| Lab | Perintah |
|---|---|
| 5.1 | `python lab5_1_classic_control/train.py` (`--seeds 1` untuk percobaan cepat) |
| 5.2 | `python lab5_2_custom_env/train.py` |
| 5.3 | `python lab5_3_portfolio_agent/test_agent.py` lalu `python lab5_3_portfolio_agent/agent.py` |
| 5.4 | `python lab5_4_torchrl/train.py` |
| 5.5 | Ikuti [`lab5_5_n8n/PANDUAN.md`](lab5_5_n8n/PANDUAN.md) |
| Capstone | `python capstone_document_analyst/agent.py` |

Agent di Lab 5.3 dan capstone butuh API key gratis dari [Groq](https://console.groq.com/keys):

```bash
export GROQ_API_KEY=key_kamu
```

Jangan simpan key di dalam file yang ikut di-commit.

<details>
<summary><b>Lab 5.6: memasang simulator drone</b></summary>

Simulator drone sebaiknya dipasang di environment terpisah dengan Python 3.10 atau lebih baru:

```bash
git clone https://github.com/utiasDSL/gym-pybullet-drones.git
pip install -e gym-pybullet-drones
python lab5_6_drone_rl/train_hover.py                # latih lalu uji
python lab5_6_drone_rl/train_hover.py --eval --gui   # lihat drone terbang
```

Di Mac, `pybullet` lebih mudah dipasang lewat conda: `conda install -c conda-forge pybullet`.
Training 300.000 langkah memakan sekitar 43 menit di CPU 2 core.

</details>

## 📁 Struktur

```
ML-5/
├── lab5_1_classic_control/     DQN vs PPO
├── lab5_2_custom_env/          environment buatan sendiri dan desain reward
├── lab5_3_portfolio_agent/     agent LLM dan tes pengamannya
├── lab5_4_torchrl/             PPO dengan TorchRL
├── lab5_5_n8n/                 workflow visual
├── lab5_6_drone_rl/            drone di simulator fisika
├── capstone_document_analyst/  gabungan materi modul 1 sampai 5
├── preliminary_study/          tugas pendahuluan (Q1 sampai Q7)
└── analysis_assignment/        analisis (Part A sampai E)
```

Laporan capstone: [`CAPSTONE_REPORT.md`](capstone_document_analyst/CAPSTONE_REPORT.md)

## ⚠️ Keterbatasan

- Hasil capstone didapat dengan `llama-3.1-8b-instant`, yang sudah dihentikan Groq. Kode sekarang memakai `openai/gpt-oss-20b`, dan keempat tugas belum diulang.
- Classifier halaman di capstone hanya dilatih dan diuji dengan gambar sintetis, dan belum tersambung ke agent.
- DQN dipakai tanpa pencarian hyperparameter, jadi hasilnya bukan batas kemampuan DQN.
- Drone dilatih dengan satu seed, dan keempat motornya diberi kecepatan yang sama. Yang dipelajari hanya ketinggian.

## 👤 Pembuat

**Hersanda Muhammad Alfarizi** · [@hersanda-cyb](https://github.com/hersanda-cyb)

Informatika, Universitas Muhammadiyah Surabaya
