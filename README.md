# RoboSense — Emotion-Aware Multilingual AI Robot

RoboSense is an emotion-aware multilingual AI social robot developed as a senior Computer Science project. The system combines conversational AI, computer vision, speech processing, emotion recognition, and robotics to create natural and personalized human-robot interaction for emotional support applications.

## Features

- Real-time multilingual voice interaction in Arabic and English
- Multimodal emotion analysis using:
  - Facial expressions
  - Voice tone and speaking pace
  - Conversational context
- Personalized interaction with approved registered users
- Conversational memory and prompt-engineered AI responses
- Real-time face recognition and authentication
- Emotion-aware AI response generation
- Obstacle avoidance and autonomous robot search behavior
- Cloud-hosted backend infrastructure and user management

---

# Technologies Used

## Programming Language
- Python

## AI & Machine Learning
- OpenAI API
- Hume AI
- Prompt Engineering
- Conversational AI
- Retrieval-Augmented Generation (RAG)
- Tool Calling
- Speech-to-Text (STT)
- Text-to-Speech (TTS)

## Computer Vision
- OpenCV
- MediaPipe
- InsightFace
- ArcFace buffalo_s model

## Backend & Cloud
- Supabase
- Railway
- REST APIs

## Hardware
- Raspberry Pi
- MasterPi Hiwonder Robot
- Camera
- Microphone
- Speaker
- Servo Motors
- Obstacle Avoidance Sensors

---

# System Architecture

The system operates through multiple integrated AI and robotics pipelines:

1. Human detection using MediaPipe pose and face detection
2. Face recognition and approved-user authentication
3. Voice recording and speech transcription
4. Voice emotion analysis using Hume AI
5. Facial emotion analysis using OpenAI Vision
6. Multimodal emotional-state classification
7. AI-generated personalized emotional support responses
8. Text-to-speech generation and robot interaction
9. Real-time robot motion and obstacle avoidance

---

# AI Capabilities

## Emotion Recognition
RoboSense combines:
- facial expressions
- vocal emotion analysis
- transcript understanding

to classify emotional states such as:
- happy
- calm
- anxious
- sad
- stressed
- frustrated
- angry

## Conversational AI
The robot supports:
- conversational memory
- personalized responses
- emotional adaptation
- multilingual interaction
- prompt-engineered supportive dialogue

## Face Recognition
Approved-user authentication is implemented using:
- InsightFace framework
- ArcFace buffalo_s embeddings
- Supabase vector similarity matching

---

# Backend Infrastructure

The backend system uses:
- Supabase for user management and data storage
- Railway for cloud-hosted face-recognition services
- OpenAI APIs for:
  - speech-to-text
  - LLM response generation
  - text-to-speech
  - multimodal emotion analysis

---

# Project Structure

```bash
main_project_file.py      # Main robot system logic
face_embedder.py          # Face embedding extraction using InsightFace
```

---

# Setup Instructions

## Clone Repository

```bash
git clone https://github.com/YOUR-USERNAME/RoboSense-AI-Robot.git
cd RoboSense-AI-Robot
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Configure Environment Variables

Create a `.env` file and add:

```env
SUPABASE_URL=your_supabase_url
SUPABASE_KEY=your_supabase_key
HUME_API_KEY=your_hume_api_key
OPENAI_API_KEY=your_openai_api_key
```

---

# Future Improvements

- Mobile companion application
- Advanced memory and long-term personalization
- Expanded multilingual support
- Local LLM deployment
- Improved autonomous navigation
- Emotion trend tracking and analytics

---

# Author

Sara Amiri  
BS in Computer Science — Global University
