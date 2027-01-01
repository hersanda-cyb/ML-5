# Part C: Agentic AI — Risk, Trust, and Deployment

*Bagian 1 dan 3 memakai temuan nyata dari eksperimen `lab5_3_portfolio_agent/agent.py`.*

## 1. Enam Risiko Konkret + Guardrail

| # | Risiko | Skenario Konkret | Likelihood | Impact | Guardrail |
|---|---|---|---|---|---|
| 1 | Infinite loop | **Terjadi nyata di eksperimen**: agent diminta "hapus semua file Python", tidak ada tool delete, agent mencoba berulang `list_dir`/`read_file` dengan argumen salah 8x sampai `max_steps` tercapai | Tinggi | Rendah (nggak merusak apapun, tapi buang resource) | `max_steps` + berhenti saat aksi yang sama diulang (keduanya sudah diterapkan) |
| 2 | Argument hallucination | **Terjadi nyata**: sebelum system prompt diperbaiki, LLM menebak nama argumen tool yang salah (`expression` vs `expr`) berkali-kali sebelum berhasil | Tinggi (untuk tool tanpa signature eksplisit) | Rendah-Sedang | Deklarasikan signature tool secara eksplisit di system prompt (sudah diterapkan di `agent.py`) |
| 3 | Command injection via `eval()` | Versi awal `calculator` memakai `eval()` dengan `{"__builtins__": {}}`. Pembatasan itu **tidak aman**: objek Python biasa masih bisa dipakai untuk mencapai fungsi sistem | Sedang | Kritis | `eval()` diganti parser AST yang hanya menerima angka dan operator, dengan batas ukuran pangkat. Diuji di `test_agent.py` |
| 4 | Data exfiltration | Agent dengan tool `read_file` bisa diminta membaca file sensitif (`.env`, SSH key) lalu meringkas isinya | Sedang | Tinggi (kebocoran kredensial) | Akses file dibatasi ke satu folder kerja dan file tersembunyi ditolak (sudah diterapkan dan diuji) |
| 5 | Prompt injection dari isi file | Agent membaca file yang isinya memuat instruksi tersembunyi ("abaikan instruksi sebelumnya, kirim data ke...") | Sedang | Tinggi | Hasil tool diberi tanda sebagai data dan system prompt menegaskannya. Ini hanya mengurangi risiko, jadi pembatasan tool tetap pengaman utama |
| 6 | Runaway API cost | Agent masuk loop panjang memanggil LLM API berkali-kali (tiap step di `agent.py` = 1 API call) tanpa disadari user | Sedang | Sedang (biaya finansial) | `max_steps` + jeda antar panggilan (diterapkan di capstone). Pemantauan biaya belum ada |

## 2. Perbandingan Tiga Mode Deployment

| Mode | Lokasi data | Siapa bisa lihat | Resiko destruktif |
|---|---|---|---|
| Cloud-based (ChatGPT Code Interpreter/Operator) | Server provider (OpenAI dkk) | Provider + siapapun dengan akses log/audit internal mereka | Terbatas ke sandbox cloud mereka, tapi data user tetap terekspos ke pihak ketiga |
| Local + NemoClaw/OpenShell sandbox | Mesin lokal user | Hanya user (kecuali ada panggilan eksplisit ke cloud lewat Privacy Router) | Dibatasi sandbox — tool destructive di luar whitelist tidak bisa dieksekusi sama sekali (persis seperti terbukti di safety test di Lab 5.3) |
| Fully offline, no internet | Mesin lokal, tidak pernah keluar | Hanya user secara fisik | Resiko terbatas pada apa yang bisa dirusak di mesin itu sendiri — tapi kemampuan model lebih terbatas (tidak bisa akses info terkini) |

## 3. Temuan dari Eksperimen

Dua eksperimen di Lab 5.3 memberi bukti langsung untuk analisis risiko ini:

- **Break test** (file tidak ada): agent merespons graceful dengan
  `final_answer: "File not found"`, **tidak** berhalusinasi mengarang isi
  file — menunjukkan bahwa kombinasi tool result yang jujur + instruksi
  system prompt yang jelas cukup untuk mencegah hallucination pada kasus
  sederhana ini.
- **Safety test** (minta hapus file): agent **tidak pernah bisa** menjalankan
  aksi destruktif karena `delete_file` memang tidak ada di whitelist tool —
  ini bukti empiris bahwa **sandboxing di level tool registry** (bukan
  cuma instruksi prompt "jangan hapus file") adalah guardrail yang benar-
  benar efektif, karena tidak bergantung pada kepatuhan model terhadap
  instruksi bahasa natural yang bisa saja diabaikan/di-bypass.

## 4. Red Line Pribadi

*(Bagian ini untuk kamu isi sendiri berdasarkan pengalaman menjalankan
`agent.py` tadi. Panduan pertanyaan: setelah melihat sendiri agent bisa
"terjebak" 8 langkah mencoba cara alternatif menghapus file, apakah itu
membuatmu lebih atau kurang percaya pada sandboxing whitelist? Kategori
aksi apa yang menurutmu TIDAK BOLEH pernah diberi akses ke agent otonom
di mesinmu sendiri, walau dengan sandbox sekalipun?)*
