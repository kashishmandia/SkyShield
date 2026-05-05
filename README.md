<div align="center">

# 🛡️ SkyShield: Autonomous RF Intrusion Detection

**AI-Powered Drone Detection System via Radio Frequency Spectrogram Analysis**

[![Python Version](https://img.shields.io/badge/Python-3.9+-blue.svg?style=for-the-badge&logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0+-orange.svg?style=for-the-badge&logo=tensorflow)](https://www.tensorflow.org/)
[![Scipy](https://img.shields.io/badge/SciPy-Signal_Processing-lightgrey.svg?style=for-the-badge&logo=scipy)](https://scipy.org/)
[![Status](https://img.shields.io/badge/Status-Completed-success.svg?style=for-the-badge)](#)

> *Transforming invisible radio waves into an impenetrable security net.*

---

</div>

## 📖 Table of Contents
- [About the Project](#-about-the-project)
- [System Architecture](#-system-architecture)
- [Key Features](#-key-features)
- [Agile Development Lifecycle](#-agile-development-lifecycle)
- [Getting Started](#-getting-started)
- [Tech Stack](#-tech-stack)

---

## 🚁 About the Project

SkyShield is an advanced Drone Intrusion Detection System (DIDS) engineered to identify and classify unauthorized Unmanned Aerial Vehicles (UAVs) entering restricted airspace. Instead of relying on traditional optical cameras, which struggle with line-of-sight and weather issues, SkyShield intercepts the invisible **Radio Frequency (RF)** communication links between a drone and its ground control station. 

By applying signal processing and a custom Convolutional Neural Network (CNN), the system differentiates between ambient RF noise (like Wi-Fi) and active drone threats in real-time.

<div align="center">
  <img src="assets/dashboard.png" alt="SkyShield Dashboard" width="800"/>
  <p><i>The SkyShield Active Alert Interface detecting a benign Wi-Fi signal.</i></p>
</div>

---

## ⚙️ System Architecture

SkyShield operates on a seamless, low-latency data pipeline:

1. **📡 Data Acquisition:** Software-Defined Radio (SDR) captures raw In-phase and Quadrature (IQ) samples from the 2.4 GHz ISM band.
2. **🔄 Preprocessing:** The `scipy.signal.stft` library applies a Short-Time Fourier Transform, converting 1D radio waves into 2D visual spectrograms (128x128 pixels).
3. **🧠 AI Inference:** A custom 3-layer CNN processes the spectrogram and outputs a Softmax prediction.
4. **🖥️ UI & Action:** The threat classification and confidence levels are rendered on the live operator dashboard.

---

## ✨ Key Features

| Feature | Description |
| :--- | :--- |
| **Real-Time Inference** | Processes and classifies live RF signals in milliseconds. |
| **Smart Alert Suppression** | Implements state-tracking to monitor present threats without causing operator alert fatigue. |
| **Configurable Thresholds** | Tune the system for different environments (e.g., minimum 85% confidence required to trigger alarms). |
| **Forensic Logging** | Automatically records event timestamps, predicted classes, and duration to an SQL/CSV database for post-incident compliance. |

---

## 📊 Agile Development Lifecycle

This project was executed using Agile methodologies across three distinct sprints. 

<details>
<summary><b>Sprint 1: Data & Inference (100% Completed)</b></summary>
<br>
Established the foundational architecture. Successfully linked the SDR hardware, built the STFT data transformation pipeline, and deployed the trained `.h5` model into the live inference script.
</details>

<details>
<summary><b>Sprint 2: Interface & Thresholds (67% Completed)</b></summary>
<br>
Transitioned the AI into a usable operator tool. Delivered the configurable sensitivity thresholds and the live graphical dashboard. <br><i>Note: The automated CNN retraining pipeline was rolled over to accommodate complex data ingestion rules.</i>
</details>

<details>
<summary><b>Sprint 3: Optimization & Forensics (100% Completed)</b></summary>
<br>
Finalized system stability. Implemented historical logging modules, alert suppression logic, and conducted end-to-end pipeline latency optimizations to guarantee real-time performance.
</details>

---

## 🚀 Getting Started

*Note: Due to GitHub's file size constraints, raw `.npy` RF datasets and the trained `.h5` model weights are hosted externally and must be downloaded separately.*

### Prerequisites
* Python 3.9 or higher
* Required packages listed in `requirements.txt`

### Installation

1. Clone the repo
   ```sh
   git clone [https://github.com/YOUR-USERNAME/SkyShield.git](https://github.com/YOUR-USERNAME/SkyShield.git)