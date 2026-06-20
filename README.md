# Gesture Math AI

*Read this in other languages: [Bahasa Indonesia](README_ID.md)*

<div align="center">
  <br/>
  <br/>

[![TypeScript](https://img.shields.io/badge/TypeScript-5.x-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/) [![React](https://img.shields.io/badge/React-19.x-61DAFB?logo=react&logoColor=black)](https://reactjs.org/) [![Electron](https://img.shields.io/badge/Electron-42.x-47848F?logo=electron&logoColor=white)](https://www.electronjs.org/) [![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-4.0-38B2AC?logo=tailwind-css&logoColor=white)](https://tailwindcss.com/) [![MediaPipe](https://img.shields.io/badge/MediaPipe-Vision-00A97F?logo=google&logoColor=white)](https://mediapipe.dev/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

_A desktop AI application based on **Computer Vision** that allows you to perform mathematical calculations using **hand gesture recognition**. It features high-precision detection, an integrated **Voice AI Tutor**, interactive practice modes, dynamic camera selection, and a highly stable UI._

  <br/>

[Documentation](#documentation--policies) · [Getting Started](#installation) · [Report Bug](#contributing)

  <br/>
</div>

## Previews

#### Main Interface & Detection

![Antarmuka Utama dan Deteksi Tangan](/.github/image.png)

#### Practice Mode & Voice Tutor

![Latihan Soal dan Feedback Suara](/.github/image2.png)

#### How to use?

![Cara Menggunakan](/.github/image3.png)

#### Confetti Celebration

![Perayaan Perhitungan Berhasil](/.github/image4.png)

## Table of Contents

- [Gesture Math AI](#gesture-math-ai)
  - [Description](#description)
  - [Core Functionality](#core-functionality)
  - [Tech Stack](#tech-stack)
  - [System Requirements](#system-requirements)
  - [Architecture](#architecture)
  - [Project Structure](#project-structure)
  - [Installation](#installation)
  - [Local Development](#local-development)
  - [Documentation & Policies](#documentation--policies)
  - [Contributing](#contributing)
  - [License](#license)

## Description

**Gesture Math AI** is a cutting-edge desktop application that bridges the gap between interactive learning and computer vision. By leveraging MediaPipe Hands, it accurately tracks hand gestures and translates them into math calculations. Whether you're counting from 1 to 10, combining two hands for double digits (up to 100), or practicing equations, the system delivers an interactive, fun, and fast experience. Complete with an intelligent Voice AI Tutor powered by Gemini TTS and a smooth UI, it's designed for modern educational experiences.

## Core Functionality

#### 1. High-Precision Gesture Recognition

- **MediaPipe Hands Integration:** Capable of high accuracy detection (up to 70-99%).
- **Advanced Logic:** Differentiates complex gestures such as back-hand vs palm, dynamically adjusting calculations. Left hand represents tens, right hand represents ones, allowing detection up to 100.
- **Smart Orientation Analysis:** Deep algorithms calculate thumb and finger angles, ensuring precise capture without false positives.

#### 2. Voice AI Tutor (Gemini TTS)

- **Interactive Speech:** The application reads out numbers, operators, and complete equations.
- **Teacher Persona:** Powered by the Gemini 2.0 Flash TTS endpoint, it mimics a warm, expressive teacher ("guru ramah") in Bahasa Indonesia to guide users through practice modes.
- **Dynamic Prompts:** Announces questions verbally (e.g., "Berapa ditambah lima sama dengan sepuluh?").

#### 3. Interactive Practice Mode (Latihan Soal)

- **Gamified Learning:** Users can enter "Practice Mode" where the system generates random math problems.
- **Missing Variables:** Questions randomly omit `num1`, `operator`, or `num2` (e.g., `50 - ? = 8`).
- **Auto-Correction & Feedback:** Provides instant visual feedback and voice correction when the right (or wrong) answer is locked via gesture.

#### 4. Dynamic Camera Selection

- **Real-Time Source Switch:** An integrated UI dropdown allowing users to switch seamlessly between available webcam devices without restarting the application.
- **Fallback Handling:** Graceful degradation if no camera is detected.

#### 5. Stable and Responsive Interface

- **Fixed Layout:** A tripartite UI design locked at 1560px width to eliminate any layout shifting during active calculation states.
- **Visual Feedback & Confetti:** Smooth, instant UI updates, auto-lock animations (3.5 seconds lock-in delay), and confetti particle celebrations upon successful calculations.

## Tech Stack

- **Frontend (UI & Logic)**:
  - **React 19 (TypeScript)**: Core framework managing application state, custom hooks, and lifecycles.
  - **Tailwind CSS v4**: Utility-first styling for rich aesthetics and dark/light mode handling.
  - **Vite**: Ultra-fast bundler and build tool.
- **Computer Vision & AI**:
  - **MediaPipe**: Uses `@mediapipe/hands` and `@mediapipe/drawing_utils` for robust, high frame-rate hand tracking.
  - **Gemini AI**: Uses Generative Language TTS endpoints for voice generation.
- **Desktop Application**:
  - **Electron**: Wrapper framework delivering native desktop capabilities.
  - **Electron Builder**: Used for packaging and creating NSIS installers.

## System Requirements

Minimum software prerequisites for running the development environment:

| Component    | Recommended Version | Description                           |
| ------------ | ------------------- | ------------------------------------- |
| **Node.js**  | **v18+** / **v20+** | JavaScript runtime for React/Electron |
| **Camera**   | **720p+ Webcam**    | Required for hand gesture capture     |
| **Internet** | **Broadband**       | Required for Gemini TTS Voice AI      |

## Architecture

The platform operates primarily as an offline-first desktop application, optionally communicating with cloud AI for voice synthesis:

1. **Camera Input Layer**: Captures video stream using native web APIs (`navigator.mediaDevices`).
2. **AI Processing Layer**: MediaPipe processes frames locally to identify 21 hand landmarks per hand in real-time.
3. **Application Logic Layer**: React state evaluates mathematical operations based on detected gestures (e.g., determining open fingers based on custom thresholding logic).
4. **Cloud TTS Layer**: Sends structured text prompts to Gemini AI APIs, decodes Base64 audio arrays to PCM, and synthesizes `audio/wav` blobs for playback.
5. **Desktop Environment Layer**: Electron securely wraps the web context, offering OS-level integration and packaged distribution.

## Project Structure

```text
gesture-math-ai/
├── electron/                   # Electron Main Process scripts (main.ts, preload)
├── public/                     # Static public assets (icons, Markdown templates)
├── src/                        # React frontend source code
│   ├── App.tsx                 # Main application component & CV logic
│   ├── fonts/                  # Local typography files
│   └── styles/                 # Global styles and Tailwind configs
├── .github/                    # Preview images for documentation
├── .env.example                # Example environment variables (GEMINI_API_KEY)
├── package.json                # Project manifest and build scripts
├── vite.config.ts              # Vite & Electron configuration
├── CHANGELOG.md                # Version history
├── CONTRIBUTING.md             # Code of Conduct
├── LICENSE                     # MIT License
├── SECURITY.md                 # Security & vulnerability reporting policy
└── VERSION_CONTROL.md          # Branching & commit strategies
```

## Installation

1. **Clone Repository**:
   ```bash
   git clone https://github.com/WayahHendra/gesture-math-ai.git
   cd gesture-math-ai
   ```
2. **Install Dependencies**:
   ```bash
   npm install
   ```
3. **Configure Environment Variables**:
   Create a `.env` file in the root directory and add your Gemini API Key for Voice AI:
   ```env
   VITE_GEMINI_API_KEY="your_api_key_here"
   ```

## Local Development

| Command           | Description                                           |
| :---------------- | :---------------------------------------------------- |
| `npm run dev`     | Start Vite dev server and launch Electron application |
| `npm run build`   | Build React web app and Electron executables (dist)   |
| `npm run preview` | Preview production build                              |

## Documentation & Policies

For complete details on system architecture, deployment strategy, and project policies, refer to the following documents:

- **Code of Conduct** – [CONTRIBUTING.md](./CONTRIBUTING.md)
- **Security Policy** – [SECURITY.md](./SECURITY.md)
- **Version Control Policy** – [VERSION_CONTROL.md](./VERSION_CONTROL.md)
- **Changelog** – [CHANGELOG.md](./CHANGELOG.md)

## Contributing

We welcome contributions! Please adhere to the **Pull Request** and **Semantic Commit** rules defined in [VERSION_CONTROL.md](./VERSION_CONTROL.md).
For security vulnerabilities, refer to [SECURITY.md](SECURITY.md).

## License

This project is licensed under the **MIT License**, see the [LICENSE](LICENSE) file for terms and conditions. Created by Pria Solo.
