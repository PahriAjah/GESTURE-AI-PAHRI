# Gesture Math AI

*Baca dalam bahasa lain: [English](README.md)*

<div align="center">
  <br/>
  <br/>

[![TypeScript](https://img.shields.io/badge/TypeScript-5.x-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/) [![React](https://img.shields.io/badge/React-19.x-61DAFB?logo=react&logoColor=black)](https://reactjs.org/) [![Electron](https://img.shields.io/badge/Electron-42.x-47848F?logo=electron&logoColor=white)](https://www.electronjs.org/) [![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-4.0-38B2AC?logo=tailwind-css&logoColor=white)](https://tailwindcss.com/) [![MediaPipe](https://img.shields.io/badge/MediaPipe-Vision-00A97F?logo=google&logoColor=white)](https://mediapipe.dev/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

_Aplikasi AI desktop berbasis **Computer Vision** yang memungkinkan Anda melakukan perhitungan matematika menggunakan **pengenalan gestur tangan**. Menampilkan deteksi presisi tinggi, **Voice AI Tutor** yang terintegrasi, mode latihan interaktif, pemilihan kamera dinamis, dan UI yang sangat stabil._

  <br/>

[Dokumentasi](#dokumentasi--kebijakan) · [Mulai](#instalasi) · [Lapor Bug](#kontribusi)

  <br/>
</div>

## Cuplikan Layar

#### Antarmuka Utama & Deteksi

![Antarmuka Utama dan Deteksi Tangan](c:/Users/USER/Desktop/project/web-app/TUBES%20POSE/.github/image.png)

#### Mode Latihan & Voice Tutor

![Latihan Soal dan Feedback Suara](c:/Users/USER/Desktop/project/web-app/TUBES%20POSE/.github/image2.png)

#### Cara Menggunakan

![Cara Menggunakan](c:/Users/USER/Desktop/project/web-app/TUBES%20POSE/.github/image3.png)

#### Perayaan Confetti

![Perayaan Perhitungan Berhasil](c:/Users/USER/Desktop/project/web-app/TUBES%20POSE/.github/image4.png)

## Daftar Isi

- [Gesture Math AI](#gesture-math-ai)
  - [Deskripsi](#deskripsi)
  - [Fitur Utama](#fitur-utama)
  - [Teknologi](#teknologi)
  - [Persyaratan Sistem](#persyaratan-sistem)
  - [Arsitektur](#arsitektur)
  - [Struktur Proyek](#struktur-proyek)
  - [Instalasi](#instalasi)
  - [Pengembangan Lokal](#pengembangan-lokal)
  - [Dokumentasi & Kebijakan](#dokumentasi--kebijakan)
  - [Kontribusi](#kontribusi)
  - [Lisensi](#lisensi)

## Deskripsi

**Gesture Math AI** adalah aplikasi desktop mutakhir yang menjembatani pembelajaran interaktif dengan visi komputer (*computer vision*). Dengan memanfaatkan MediaPipe Hands, aplikasi ini secara akurat melacak gestur tangan dan menerjemahkannya ke dalam perhitungan matematika. Baik Anda menghitung dari 1 hingga 10, menggabungkan dua tangan untuk dua digit (hingga 100), atau berlatih soal matematika, sistem ini memberikan pengalaman yang interaktif, menyenangkan, dan cepat. Dilengkapi dengan Voice AI Tutor cerdas bertenaga Gemini TTS dan UI yang mulus, aplikasi ini dirancang untuk pengalaman edukasi modern.

## Fitur Utama

#### 1. Pengenalan Gestur Presisi Tinggi

- **Integrasi MediaPipe Hands:** Mampu melakukan deteksi dengan akurasi tinggi (hingga 70-99%).
- **Logika Canggih:** Membedakan gestur rumit seperti punggung tangan (hitam) vs telapak tangan (putih), menyesuaikan perhitungan secara dinamis. Tangan kiri mewakili puluhan, tangan kanan mewakili satuan, memungkinkan deteksi hingga 100.
- **Analisis Orientasi Pintar:** Algoritma mendalam menghitung sudut jempol dan jari, memastikan tangkapan yang presisi tanpa deteksi palsu.

#### 2. Voice AI Tutor (Gemini TTS)

- **Suara Interaktif:** Aplikasi akan membacakan angka, operator, dan persamaan matematika secara utuh.
- **Persona Guru:** Digerakkan oleh *endpoint* Gemini 2.0 Flash TTS, meniru gaya guru ramah yang ekspresif dalam bahasa Indonesia untuk memandu pengguna dalam mode latihan.
- **Prompt Dinamis:** Mengumumkan soal secara verbal (misal, "Berapa ditambah lima sama dengan sepuluh?").

#### 3. Mode Latihan Interaktif (Latihan Soal)

- **Pembelajaran *Gamified*:** Pengguna dapat masuk ke "Mode Latihan" di mana sistem menghasilkan soal matematika secara acak.
- **Variabel Hilang:** Pertanyaan akan menghilangkan `num1`, `operator`, atau `num2` secara acak (misal, `50 - ? = 8`).
- **Koreksi Otomatis & Umpan Balik:** Memberikan umpan balik visual dan koreksi suara instan saat jawaban yang benar (atau salah) dikunci melalui gestur.

#### 4. Pemilihan Kamera Dinamis

- **Ganti Sumber Secara Real-Time:** Dropdown UI terintegrasi yang memungkinkan pengguna beralih mulus antar perangkat webcam yang tersedia tanpa memulai ulang aplikasi.
- **Penanganan Gagal (Fallback):** Degradasi yang aman jika tidak ada kamera yang terdeteksi.

#### 5. Antarmuka Stabil dan Responsif

- **Tata Letak Tetap:** Desain antarmuka *tripartite* terkunci pada lebar 1560px untuk mengeliminasi pergeseran tata letak selama perhitungan berjalan.
- **Umpan Balik Visual & Confetti:** Pembaruan UI yang instan, animasi penguncian otomatis (jeda 3.5 detik), dan perayaan partikel confetti saat berhasil menyelesaikan perhitungan.

## Teknologi

- **Frontend (UI & Logika)**:
  - **React 19 (TypeScript)**: Kerangka kerja utama yang mengelola *state*, *custom hooks*, dan siklus aplikasi.
  - **Tailwind CSS v4**: *Styling* berbasis utilitas untuk estetika premium dan mode gelap/terang.
  - **Vite**: *Bundler* dan alat *build* yang sangat cepat.
- **Computer Vision & AI**:
  - **MediaPipe**: Menggunakan `@mediapipe/hands` dan `@mediapipe/drawing_utils` untuk pelacakan tangan yang kuat dengan *frame-rate* tinggi.
  - **Gemini AI**: Menggunakan *endpoint* Generative Language TTS untuk pembuatan suara.
- **Aplikasi Desktop**:
  - **Electron**: Kerangka kerja pembungkus untuk memberikan kemampuan desktop *native*.
  - **Electron Builder**: Digunakan untuk *packaging* dan pembuatan installer NSIS.

## Persyaratan Sistem

Prasyarat perangkat lunak minimum untuk menjalankan aplikasi:

| Komponen     | Versi Rekomendasi   | Deskripsi                               |
| ------------ | ------------------- | --------------------------------------- |
| **Node.js**  | **v18+** / **v20+** | Runtime JavaScript untuk React/Electron |
| **Kamera**   | **Webcam 720p+**    | Diperlukan untuk penangkapan gestur     |
| **Internet** | **Broadband**       | Diperlukan untuk Voice AI Gemini TTS    |

## Arsitektur

Platform ini pada dasarnya beroperasi sebagai aplikasi desktop *offline-first*, yang secara opsional berkomunikasi dengan AI cloud untuk sintesis suara:

1. **Lapisan Input Kamera**: Menangkap aliran video menggunakan Web API *native* (`navigator.mediaDevices`).
2. **Lapisan Pemrosesan AI**: MediaPipe memproses *frame* secara lokal untuk mengidentifikasi 21 *landmark* di setiap tangan secara *real-time*.
3. **Lapisan Logika Aplikasi**: React mengevaluasi operasi matematika berdasarkan gestur yang terdeteksi (contoh: menentukan jari yang terbuka berdasarkan *thresholding* kustom).
4. **Lapisan Cloud TTS**: Mengirim teks terstruktur ke Gemini AI API, mendekode *array* Base64 ke PCM, dan mensintesis *blob* `audio/wav` untuk diputar.
5. **Lapisan Lingkungan Desktop**: Electron membungkus konteks web secara aman, menawarkan integrasi OS tingkat lanjut.

## Struktur Proyek

```text
gesture-math-ai/
├── electron/                   # Skrip Main Process Electron (main.ts, preload)
├── public/                     # Aset publik statis (ikon, template Markdown)
├── src/                        # Kode sumber frontend React
│   ├── App.tsx                 # Komponen aplikasi utama & logika CV
│   ├── fonts/                  # File tipografi lokal
│   └── styles/                 # Gaya global dan konfigurasi Tailwind
├── .github/                    # Gambar pratinjau untuk dokumentasi
├── .env.example                # Contoh variabel lingkungan (GEMINI_API_KEY)
├── package.json                # Manifest proyek dan skrip build
├── vite.config.ts              # Konfigurasi Vite & Electron
├── CHANGELOG.md                # Riwayat versi
├── CONTRIBUTING.md             # Code of Conduct (Tata Tertib)
├── LICENSE                     # Lisensi MIT
├── SECURITY.md                 # Kebijakan keamanan & pelaporan kerentanan
└── VERSION_CONTROL.md          # Strategi branching & commit
```

## Instalasi

1. **Clone Repositori**:
   ```bash
   git clone https://github.com/WayahHendra/gesture-math-ai.git
   cd gesture-math-ai
   ```
2. **Instal Dependensi**:
   ```bash
   npm install
   ```
3. **Konfigurasi Variabel Lingkungan**:
   Buat file `.env` di direktori *root* dan tambahkan Gemini API Key Anda untuk Voice AI:
   ```env
   VITE_GEMINI_API_KEY="api_key_anda_disini"
   ```

## Pengembangan Lokal

| Perintah          | Deskripsi                                             |
| :---------------- | :---------------------------------------------------- |
| `npm run dev`     | Mulai server Vite dev dan luncurkan aplikasi Electron |
| `npm run build`   | Build web React dan executable Electron (dist)        |
| `npm run preview` | Pratinjau hasil build produksi                        |

## Dokumentasi & Kebijakan

Untuk detail lengkap tentang arsitektur sistem, strategi penerapan, dan kebijakan proyek, lihat dokumen berikut:

- **Tata Tertib** – [CONTRIBUTING.md](./CONTRIBUTING.md)
- **Kebijakan Keamanan** – [SECURITY.md](./SECURITY.md)
- **Kebijakan Kontrol Versi** – [VERSION_CONTROL.md](./VERSION_CONTROL.md)
- **Changelog** – [CHANGELOG.md](./CHANGELOG.md)

## Kontribusi

Kami menyambut kontribusi! Harap patuhi aturan **Pull Request** dan **Semantic Commit** yang didefinisikan dalam [VERSION_CONTROL.md](./VERSION_CONTROL.md).
Untuk kerentanan keamanan, merujuk ke [SECURITY.md](SECURITY.md).

## Lisensi

Proyek ini dilisensikan di bawah **Lisensi MIT**, lihat file [LICENSE](LICENSE) untuk syarat dan ketentuannya. Dibuat oleh Pria Solo.
