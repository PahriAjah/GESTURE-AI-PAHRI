# Changelog – Gesture Math AI

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Released]

### [v1.0.3] - 2026-06-20
**Stable Release: Advanced Voice AI Tutor & UI Stabilization**

#### Added
- **Voice AI Tutor Integration**: Added intelligent voice synthesis using Gemini 2.0 Flash TTS. The application now acts as a "guru ramah" (friendly teacher), reading out numbers, operators, and providing vocal feedback in Bahasa Indonesia.
- **Interactive Practice Mode (Latihan Soal)**: Introduced a gamified learning experience where the system asks users to fill in the missing variable (`num1`, `operator`, or `num2`) using hand gestures (e.g., `50 - ? = 8`).
- **Dynamic Camera Selection UI**: Added a dropdown interface allowing users to seamlessly switch between available webcam devices in real-time without needing to restart the application.
- **Confetti Celebrations**: Integrated `canvas-confetti` to trigger visual particle celebrations when a user successfully completes a calculation or practice question.
- **Help/Instructions Modal**: Added an interactive instructional section detailing the rules of gestures, operations, and quick examples.

#### Changed
- **Hand Detection Heuristics**: Drastically refined the MediaPipe hand detection logic. Specifically, enhanced the heuristics to accurately differentiate between back-hand (punggung/hitam) and palm (telapak/putih) orientation, ensuring the thumb is correctly ignored to avoid miscounting (achieving up to 70-99% accuracy).
- **UI Layout Stabilization**: Locked the overall application display width to `1560px`. Implemented a rigid tripartite design layout to completely prevent responsive container contraction or component shifting during active math operations.
- **Number Mode Logic**: Enhanced double-hand reading logic. Left hand now strictly represents tens (puluhan) and right hand represents ones (satuan), reliably supporting calculations from 0 up to 100.
- **Auto-Lock Mechanism**: Tuned the auto-lock delay to 3.5 seconds (`AUTO_LOCK_DELAY_MS = 3500`), giving users enough time to present their gesture stably before capturing the input.

#### Fixed
- Fixed an issue where the UI would contract/shift when the user switched from a resting state to an active calculation state.
- Fixed an edge case where counting `9` would sometimes be registered as `10` by improving the 'long finger + 5' thumb exclusion rule for back-hand gestures.
- Implemented graceful degradation for scenarios where the `VITE_GEMINI_API_KEY` is missing or invalid, allowing the app to run smoothly without the Voice AI feature crashing the main thread.

---

### [v1.0.2] - 2026-06-15
**Feature Release: Double Hand Tracking & Operators**

#### Added
- **Two-Handed Input**: Implemented the ability to read two hands simultaneously.
- **Math Operators Recognition**: Added gesture logic to recognize basic mathematical operators: Addition (`+`), Subtraction (`-`), Multiplication (`x`), and Division (`:`).
- **Visual Feedback System**: The interface now displays the currently detected number or operator live on the screen before locking it in.

#### Changed
- Upgraded `@mediapipe/hands` and `@mediapipe/drawing_utils` to ensure the latest stable tracking confidence.
- Optimized canvas drawing utilities to render hand landmarks and connectors with better frame-rate performance.

#### Fixed
- Fixed a bug where a single hand moving rapidly out of the camera frame would crash the tracking loop.

---

### [v1.0.1] - 2026-06-10
**Improvement Release: UI Modernization**

#### Added
- Implemented **Tailwind CSS v4** for utility-first, highly responsive styling.
- Added dark/light aesthetic support for the main application window.
- Integrated standard typography (Google Fonts) for better readability.

#### Changed
- Refactored the main React component (`App.tsx`) to split tracking state from the rendering state.
- Transitioned the desktop build process to use `electron-builder` with an NSIS target for Windows executable installers.

---

### [v1.0.0] - 2026-06-01
**Initial Release: Gesture Math Core**

#### Added
- Core MediaPipe Hand Tracking integration.
- Ability to count single-hand fingers (1 to 5).
- Basic Electron wrapper for local desktop execution.
- Project structure setup using Vite, React 19, and TypeScript.
