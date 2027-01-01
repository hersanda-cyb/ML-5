# Lab 5.5: Workflow agent visual dengan n8n

`workflow.json` berisi dua alur yang siap diimpor.

```mermaid
flowchart LR
    A[Webhook] --> B[Groq: ringkas dan nilai sentimen] --> C[Ambil ringkasan] --> D{Sentimen negatif?}
    D -- ya --> E[Perlu dicek manusia]
    D -- tidak --> F[Diproses otomatis]
```

```mermaid
flowchart LR
    G[Tombol Execute] --> H[5 teks contoh] --> I[Pecah per teks] --> J[Ulangi tiap teks]
    J --> K[Proses satu teks] --> J
    J -- selesai --> L[Gabungkan hasil]
```

## 1. Jalankan n8n

```bash
npx n8n
```

Buka http://localhost:5678 lalu buat akun lokal saat diminta. Workflow ini butuh n8n versi 2.

## 2. Impor workflow

Buat workflow baru, buka menu tiga titik di kanan atas, pilih **Import from File**, lalu pilih `workflow.json`.

## 3. Pasang API key sebagai credential

Key **jangan** ditulis di kolom header, karena ikut tersimpan saat workflow diekspor.

1. Buka node **Groq: ringkas dan nilai sentimen**.
2. Di bagian **Header Auth**, pilih **Create new credential**.
3. Isi Name dengan `Authorization` dan Value dengan `Bearer` diikuti spasi dan key dari https://console.groq.com/keys.

File hasil ekspor hanya memuat nama credential, bukan isi key.

## 4. Aktifkan dan coba

Aktifkan (Publish) workflow, lalu dari folder ini:

```bash
python jalankan_n8n.py
python jalankan_n8n.py --text "Saya senang, semuanya lancar."
```

Balasan berisi `summary_result` dan `status`. Teks bernada negatif mendapat status `FLAGGED FOR HUMAN REVIEW`.

Untuk alur kedua, klik **Execute workflow** di editor dan lihat hasil node **Gabungkan hasil**.

## Refleksi

- **Kelebihan**: alurnya kelihatan, jadi gampang dipahami dan diubah tanpa banyak kode.
- **Kekurangan**: ribet kalau logikanya rumit, karena satu perubahan kecil bisa berarti mengatur banyak node.
- **Kapan pindah ke Python**: saat butuh tes otomatis dan kontrol penuh, misalnya untuk pengaman seperti di Lab 5.3.

## Status pengujian

Kedua alur sudah dijalankan di n8n 2.10 memakai server tiruan pengganti Groq: pengiriman teks, percabangan sentimen, dan perulangan lima teks berjalan benar. Kualitas ringkasan dari model Groq asli belum diuji dengan versi workflow ini.
