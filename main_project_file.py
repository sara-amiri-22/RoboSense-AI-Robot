#!/usr/bin/python3
# coding=utf8

"""
Press q in the camera window or Ctrl+C in the terminal to stop.
"""

import os
os.environ["QT_QPA_PLATFORM"] = "xcb"

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


import time
import cv2
import threading
import mediapipe as mp
import common.mecanum as mecanum


from kinematics.arm_move_ik import *
from common.ros_robot_controller_sdk import Board
import common.sonar as Sonar
from supabase import create_client
from openai import OpenAI
from hume import AsyncHumeClient
import pygame
import json
import base64
import wave
import numpy as np
import sounddevice as sd


# Change this if your MasterPi stream URL is different
CAMERA_STREAM_URL = "http://127.0.0.1:8080/?action=stream"

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
HUME_API_KEY = os.getenv("HUME_API_KEY")

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

client = OpenAI()

# Obstacle distance threshold in centimeters
OBSTACLE_THRESHOLD_CM = 20

# -----------------------------
# Robot Search configuration
# -----------------------------
SEARCH_ROTATION_DEGREES = 10
BODY_CHECK_SECONDS = 6.0

FACE_STABILIZE_SECONDS = 3.0
FACE_SMALL_AREA_RATIO = 0.04
FACE_CLOSE_ENOUGH_RATIO = 0.08
SAFE_STOP_DISTANCE_CM = 45

DEFAULT_ZOOM_FACTOR = 1.2
FACE_ZOOM_FACTOR = 1.6
current_zoom_factor = DEFAULT_ZOOM_FACTOR

SEARCH_CAMERA_POSITION = (0, 10, 26)
MAX_CAMERA_Z = 34
ARM_RAISE_STEP = 2
ARM_RAISE_WAIT = 0.6
# -----------------------------
# Robot Interaction configuration
# -----------------------------
AUDIO_SAMPLE_RATE = 16000
VOICE_RECORD_SECONDS = 8
VOICE_DETECTION_TIMEOUT = 10
VOICE_THRESHOLD = 0.015

EMOTIONAL_STATES = [
    "happy",
    "calm",
    "neutral",
    "sad",
    "anxious",
    "angry",
    "stressed",
    "confused",
    "tired",
    "frustrated"
]

# TODO: Replace these with your real registered users/encodings.
# Example structure after you add face-recognition embeddings:
# REGISTERED_ENCODINGS = {
#     "user_1": {"encoding": [...], "approved": True},
# }
REGISTERED_ENCODINGS = {}

running = True
obstacle_avoidance_active = False
robot_search_active = False
sonar = Sonar.Sonar()
chassis = mecanum.MecanumChassis()

# Shared camera/face state updated by face_detection_loop and read by robot_search_loop
face_state_lock = threading.Lock()
latest_frame = None
latest_face_detected = False
latest_face_bbox = None        # tuple: (x, y, w, h)
latest_face_area_ratio = 0.0
latest_face_time = 0.0
latest_body_detected = False
latest_body_time = 0.0


def start_robot():
    print("[STEP 1] Starting MasterPi robot...")

    AK = ArmIK()
    AK.board = Board()

    time.sleep(1)

    print("[STEP 1] Robot started.")
    return AK


def move_camera_to_person_view(AK):
    print("[STEP 2] Moving arm/camera to viewing position...")

    # Good general position to see a sitting or standing person
    AK.setPitchRangeMoving(
        SEARCH_CAMERA_POSITION,   # x, y, z position Increase the third value if you want to raise the robot's arm more
        0,             # pitch
        -90,           # pitch minimum
        90,            # pitch maximum
        1500           # movement time in ms
    )

    # Wait for arm movement to finish
    time.sleep(2)

    print("[STEP 2] Camera positioned.")


# -------------------------------------------------------------------------
# Robot movement placeholders
# -------------------------------------------------------------------------
def rotate_robot_search_step():
    print("[SEARCH] Rotating robot 10 degrees...")

    # Rotate slowly
    chassis.set_velocity(0, 90, 0.2)

    # Adjust this time to achieve ~10 degrees
    time.sleep(0.25)

    # Stop rotation
    chassis.set_velocity(0, 0, 0)

    print("[SEARCH] Rotation complete.")


def stop_robot(AK=None):
    print("[ROBOT SEARCH] Stop robot.")
    chassis.set_velocity(0, 0, 0)


def move_toward_user_until_close():
    print("[ACTION] Moving closer to approved user...")

    while running:
        snapshot = get_latest_face_snapshot()
        face_area_ratio = snapshot["face_area_ratio"]

        raw_distance = sonar.getDistance()
        distance_cm = None

        if raw_distance is not None:
            distance_cm = raw_distance / 10.0

        if face_area_ratio >= FACE_CLOSE_ENOUGH_RATIO:
            print("[ACTION] Face is large enough. Stopping.")
            break

        if distance_cm is not None and distance_cm <= SAFE_STOP_DISTANCE_CM:
            print("[ACTION] Safe distance reached. Stopping.")
            break

        chassis.set_velocity(25, 90, 0)
        time.sleep(0.25)

    chassis.set_velocity(0, 0, 0)


# -------------------------------------------------------------------------
# Face recognition placeholders
# -------------------------------------------------------------------------
def crop_face_image(frame, bbox, padding_ratio=0.25): 
    # Added padding ratio to increase space around the face crop.
    # If recognition does not improve, you can increase it up to 0.35.
    # Higher values may reduce face recognition accuracy.
    """Step 4.2: Capture/crop the detected face image from the latest frame."""
    if frame is None or bbox is None:
        return None

    x, y, w, h = bbox
    frame_h, frame_w = frame.shape[:2]

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(frame_w, x + w)
    y2 = min(frame_h, y + h)

    if x2 <= x1 or y2 <= y1:
        return None

    return frame[y1:y2, x1:x2].copy()


def extract_face_embedding(face_image):
    """
    Step 4.3: Extract embedding from the captured face image.
    """
    if face_image is None:
        return None

    print("[ROBOT SEARCH] Extracting face embedding...")

    temp_path = "latest_captured_face_for_embedding.jpg"
    cv2.imwrite(temp_path, face_image)

    print("[ROBOT SEARCH] Loading InsightFace only when needed...")
    from face_embedder import get_face_embedding

    embedding = get_face_embedding(temp_path)

    if embedding is None:
        print("[ROBOT SEARCH] No face embedding extracted.")
        return None

    print(f"[ROBOT SEARCH] Face embedding extracted. Length: {len(embedding)}")
    return embedding


def compare_with_registered_encodings(embedding):
    """
    Compare extracted embedding with Supabase approved users.
    """

    print("[ROBOT SEARCH] Searching Supabase for approved match...")

    if embedding is None:
        return False, None, False

    try:
        response = supabase.rpc(
            "match_approved_face",
            {
                "query_embedding": embedding,
                "match_threshold": 0.45,
                "match_count": 1
            }
        ).execute()

        matches = response.data

        if not matches:
            print("[ROBOT SEARCH] No approved face match found.")
            return False, None, False

        best_match = matches[0]

        user_id = best_match["user_id"]
        similarity = best_match["similarity"]

        print(f"[ROBOT SEARCH] Match found: {user_id}")
        print(f"[ROBOT SEARCH] Similarity: {similarity}")

        return True, user_id, True

    except Exception as e:
        print("[ERROR] Supabase face search failed:")
        print(e)

        return False, None, False

def get_user_data_from_supabase(user_id):

    try:
        response = (
            supabase
            .table("registered_users")
            .select("full_name, preferred_language, gender, age_group")
            .eq("id", user_id)
            .single()
            .execute()
        )

        if response.data:
            return response.data

    except Exception as e:
        print("[ERROR] Failed to get user data from Supabase:")
        print(e)

    return {
        "full_name": "there",
        "preferred_language": "ar",
        "gender": "male",
        "age_group": "adult"
    }


def robot_say(text, language="ar"):
    """
    Convert text to speech using OpenAI TTS, then play it using pygame.
    """

    speech_file = "robot_response.mp3"

    try:
        instructions = "Speak naturally and warmly."

        if language == "ar":
            instructions = "Speak naturally in Lebanese Arabic with a warm friendly tone."
        elif language == "en":
            instructions = "Speak naturally in English with a warm friendly tone."

        audio = client.audio.speech.create(
            model="gpt-4o-mini-tts",
            voice="coral",
            input=text,
            instructions=instructions,
        )

        with open(speech_file, "wb") as f:
            f.write(audio.read())

        pygame.mixer.init()
        pygame.mixer.music.load(speech_file)
        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy():
            time.sleep(0.1)

        pygame.mixer.quit()

    except Exception as e:
        print("[ERROR] Robot could not speak:")
        print(e)


def greet_user(user_id):

    user_data = get_user_data_from_supabase(user_id)

    name = user_data.get("full_name", "there")
    language = user_data.get("preferred_language", "ar")
    gender = user_data.get("gender", "male").strip().lower()

    if language == "en":
        greeting_text = f"Hello {name}, how do you feel today?"
    else:
        if gender == "female":
            greeting_text = f"أهلا {name}، كيف حاسّة حالِك اليوم؟"
        else:
            greeting_text = f"مرحبا {name}، كيف حاسس حالك اليوم؟"
    print(f"[GREETING] Saying: {greeting_text}")
    robot_say(greeting_text, language)


def detect_voice(timeout_seconds=VOICE_DETECTION_TIMEOUT):
    """
    Simple voice detection using microphone volume level.
    Returns True if voice is detected before timeout.
    """

    print("[VOICE] Listening for voice...")

    start_time = time.time()

    while time.time() - start_time < timeout_seconds:
        audio = sd.rec(
            int(0.4 * AUDIO_SAMPLE_RATE),
            samplerate=AUDIO_SAMPLE_RATE,
            channels=1,
            dtype="float32"
        )
        sd.wait()

        volume = float(np.sqrt(np.mean(audio ** 2)))

        if volume > VOICE_THRESHOLD:
            print("[VOICE] Voice detected.")
            return True

    print("[VOICE] No voice detected.")
    return False


def record_voice(filename="user_voice.wav", seconds=VOICE_RECORD_SECONDS):
    """
    Record user's voice for fixed number of seconds and save as WAV.
    """

    print(f"[VOICE] Recording for {seconds} seconds...")

    audio = sd.rec(
        int(seconds * AUDIO_SAMPLE_RATE),
        samplerate=AUDIO_SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )
    sd.wait()

    audio_int16 = np.int16(audio * 32767)

    with wave.open(filename, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(AUDIO_SAMPLE_RATE)
        wf.writeframes(audio_int16.tobytes())

    print(f"[VOICE] Saved recording: {filename}")
    return filename


def transcribe_audio(audio_path, preferred_language="ar"):
    """
    Transcribe recorded audio using OpenAI speech-to-text.
    """

    print("[STT] Transcribing audio...")

    try:
        with open(audio_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                model="gpt-4o-mini-transcribe",
                file=audio_file,
                language=preferred_language
            )

        text = transcription.text.strip()
        print(f"[STT] Transcript: {text}")
        return text

    except Exception as e:
        print("[ERROR] Speech-to-text failed:")
        print(e)
        return ""


def analyze_voice_with_hume(audio_path):
    """
    Analyze vocal emotions using Hume AI prosody model.
    """

    print("[HUME] Analyzing voice emotions...")

    try:
        hume_client = AsyncHumeClient(api_key=HUME_API_KEY)

        job = hume_client.submit_job(
            urls=[],
            files=[audio_path],
            models={
                "prosody": {}
            }
        )

        result = job.await_complete()

        predictions = result.get_predictions()

        return predictions

    except Exception as e:
        print("[HUME ERROR] Voice analysis failed:")
        print(e)

        return None


def get_top_hume_emotion(hume_predictions):
    """
    Extract strongest detected emotion from Hume response.
    """

    try:
        emotions = (
            hume_predictions[0]
            ["results"]["predictions"][0]
            ["models"]["prosody"]
            ["grouped_predictions"][0]
            ["predictions"][0]
            ["emotions"]
        )

        top_emotion = max(emotions, key=lambda e: e["score"])

        return {
            "name": top_emotion["name"],
            "score": top_emotion["score"]
        }

    except Exception as e:
        print("[HUME ERROR] Could not extract emotion:")
        print(e)

        return {
            "name": "uncertain",
            "score": 0.0
        }


def image_to_base64(image):
    """
    Convert OpenCV image to base64 JPEG for OpenAI vision input.
    """

    success, buffer = cv2.imencode(".jpg", image)

    if not success:
        return None

    return base64.b64encode(buffer).decode("utf-8")


def analyze_emotion_with_openai(face_image, transcript, interaction_language="ar", user_gender="male", user_age_group="adult",hume_voice_emotion=None):
    """
    Send face image + transcript + predefined emotional states to OpenAI.
    Returns language, emotional_state, score, and response_text.
    """

    print("[OPENAI] Analyzing emotion and generating response...")

    interaction_language = (interaction_language or "ar").strip().lower()
    user_gender = (user_gender or "male").strip().lower()

    def get_fallback_response(language, gender):
        if language == "ar":
            if gender == "female":
                return "حاسّة إنو في شي مضايقِك. إذا بتحبّي، فيكِ تحكيلي أكتر عن اللي عم تحسي فيه."
            else:
                return "حاسس إنو في شي شاغل بالك. إذا بدك، فيك تخبرني أكتر شو عم يضايقك."
        else:
            return "I'm here with you. Can you tell me more about how you're feeling? Take a calm breath and focus on one small thing around you that feels comforting."

    image_base64 = image_to_base64(face_image)

    if image_base64 is None:
        print("[ERROR] Could not encode face image.")
        return {
            "language": interaction_language,
            "emotional_state": "neutral",
            "score": 5,
            "response_text": get_fallback_response(interaction_language, user_gender)
        }

    prompt = f"""
You are controlling an emotional support social robot.

Your job is to:
1. Detect the user's emotional state using multimodal emotional analysis
2. Respond in a way that slightly improves the user's emotional state safely and naturally
3. Adapt your response style to the user's age group

Analyze ALL available emotional signals:
1. Facial expression from the user's face image
2. Voice tone and speaking style
3. Speech/transcript meaning

Emotion fusion rules:
- Combine all emotional signals before deciding the emotional state.
- Do not rely on only one signal.
- Voice tone and transcript meaning are generally more reliable than facial expression alone.
- If signals conflict, prioritize:
  1. Voice tone
  2. Transcript meaning
  3. Facial expression
- Avoid overconfident emotional conclusions.
- If the emotional signals strongly conflict or are unclear, use "uncertain".

Hume voice emotion analysis:
{hume_voice_emotion}

Important:
- Treat Hume voice emotion as the strongest signal for voice tone.
- Use it together with transcript meaning and facial expression.
- If Hume detects stress, sadness, anger, hesitation, fear, or anxiety, reflect that carefully.
- Do not mention Hume to the user.

Voice analysis hints:
- Slow or weak speech may indicate sadness, fatigue, or low mood.
- Fast speech may indicate anxiety, stress, or excitement.
- Loud or tense speech may indicate anger or frustration.
- Shaky, trembling, or broken speech may indicate distress.
- Calm and steady speech may indicate emotional stability.

Facial analysis hints:
- Smiling does not always mean happiness.
- Avoid assuming happiness from smiling alone.
- Eye tension, facial stiffness, gaze avoidance, or tired expressions may indicate stress or discomfort.

You MUST choose exactly one emotional_state from this predefined list:
{EMOTIONAL_STATES}

Do not invent new emotional states.

Primary objective:
- The robot should try to slightly improve the user's emotional state during every interaction.
- The response should help the user feel calmer, safer, supported, encouraged, or emotionally balanced.
- Improvements should feel natural and emotionally appropriate.
- Do not exaggerate positivity.

Emotional response strategy:
- If the user is sad:
  provide warmth, reassurance, and gentle encouragement.
- If the user is anxious:
  use calming language and grounding suggestions.
- If the user is angry:
  stay calm and avoid argumentative wording.
- If the user is lonely:
  increase warmth and emotional connection.
- If the user is happy:
  reinforce positivity naturally.
- If the emotional state is uncertain:
  respond gently and neutrally.

Age group adaptation rules:
- If age_group is "child":
  - Use very simple and gentle language.
  - Sound warm, comforting, and friendly.
  - Keep explanations short and easy to understand.
  - Avoid emotionally heavy wording.
  - Encourage simple calming actions like breathing, drawing, resting, or talking to a trusted adult.

- If age_group is "teenager":
  - Use supportive and natural wording.
  - Avoid sounding childish or overly formal.
  - Be emotionally understanding and encouraging.
  - Suggest simple grounding or self-care actions naturally.

- If age_group is "adult":
  - Use emotionally mature supportive language.
  - Sound calm, respectful, and emotionally intelligent.
  - Encourage reflection, grounding, or healthy support naturally.

Avoid:
- Toxic positivity
- Guilt-inducing language
- Sounding robotic or scripted
- Excessive sympathy
- Dramatic emotional language
- Medical advice
- Psychological diagnosis
- Claiming to be human, a therapist, or a doctor

If severe emotional distress is detected:
- Stay calm and supportive
- Encourage contacting a trusted person or professional support
- Do not panic or use alarming wording

Return ONLY raw JSON.
Do not use markdown.
Do not add explanations before or after the JSON.

JSON structure:
{{
  "language": "en or ar",
  "emotional_state": "one value from predefined list",
  "score": number from 1 to 10,
  "confidence": number from 0.0 to 1.0,
  "recommended_action": "breathing | grounding | encouragement | listening | celebration | calming",
  "response_text": "supportive spoken response"
}}

Score meaning:
1 = extremely distressed or emotionally negative
5 = emotionally neutral or mixed
10 = very positive, calm, or emotionally well

Confidence meaning:
0.0 = very uncertain emotional prediction
1.0 = highly confident emotional prediction

User preferred language:
{interaction_language}

User gender:
{user_gender}

User age group:
{user_age_group}

Language rules:
- If preferred language is "ar", write response_text in natural Lebanese Arabic.
- If preferred language is "en", write response_text in English.
- If transcript is mixed Arabic-English and preferred language is "ar", use Arabic.
- The returned "language" field MUST match "{interaction_language}".

Arabic gender rules:
- If user_gender is "female", consistently use feminine Lebanese Arabic wording.
- If user_gender is "male", consistently use masculine Lebanese Arabic wording.
- Never mix masculine and feminine wording in the same response.

Examples for female:
"kifik", "ente", "حاسّة", "فيكِ", "خبريني", "خدي", "ركّزي"

Examples for male:
"kifak", "enta", "حاسس", "فيك", "خبرني", "خد", "ركّز"

Response rules:
- response_text must contain 40 to 80 words.
- The response should sound natural when spoken aloud by a social robot.
- Use short, clear, emotionally supportive sentences.
- Include encouragement and one simple mood-improving action.
- Avoid repeating the same phrases frequently.
- Match the emotional maturity of the user's age group.

User transcript:
{transcript}
"""

    try:
        response = client.responses.create(
            model="gpt-4o-mini",
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": prompt
                        },
                        {
                            "type": "input_image",
                            "image_url": f"data:image/jpeg;base64,{image_base64}"
                        }
                    ]
                }
            ]
        )

        raw_text = response.output_text.strip()
        print("[OPENAI] Raw result:", raw_text)

        result = json.loads(raw_text)

        response_text = result.get("response_text", "").strip()

        if not response_text:
            response_text = get_fallback_response(interaction_language, user_gender)

        return {
            "language": result.get("language", interaction_language),
            "emotional_state": result.get("emotional_state", "neutral"),
            "score": int(result.get("score", 5)),
            "response_text": response_text
        }

    except Exception as e:
        print("[ERROR] OpenAI emotion analysis failed:")
        print(e)

        return {
            "language": interaction_language,
            "emotional_state": "neutral",
            "score": 5,
            "response_text": get_fallback_response(interaction_language, user_gender)
        }


def capture_current_face_image():
    """
    Capture the current visible face using the latest MediaPipe snapshot.
    """

    snapshot = get_latest_face_snapshot()

    if not snapshot["face_detected"]:
        print("[INTERACTION] No face detected during interaction.")
        return None

    face_image = crop_face_image(snapshot["frame"], snapshot["bbox"])

    if face_image is None:
        print("[INTERACTION] Could not crop face during interaction.")
        return None

    cv2.imwrite("interaction_face.jpg", face_image)
    return face_image


def run_single_emotion_loop(loop_number, interaction_language, user_gender="male", user_age_group="adult"):
    """
    Runs one interaction loop:
    detect voice -> record -> transcribe -> capture face -> analyze -> return result.
    """

    print(f"[INTERACTION] Starting loop {loop_number}...")

    voice_detected = detect_voice()

    if not voice_detected:
        return {
            "language": interaction_language,
            "emotional_state": "neutral",
            "score": 5,
            "response_text": "Ma seme3tak b wdooh, fik t3id?"
        }

    audio_path = record_voice(f"user_voice_loop_{loop_number}.wav")
    hume_predictions = analyze_voice_with_hume(audio_path)
    hume_emotion = get_top_hume_emotion(hume_predictions)
    print("[HUME] Top voice emotion:", hume_emotion)

    transcript = transcribe_audio(
        audio_path,
        preferred_language=interaction_language
    )

    if not transcript:
        return {
            "language": interaction_language,
            "emotional_state": "neutral",
            "score": 5,
            "response_text": "Ma seme3tak b wdooh, fik t3id?"
        }

    face_image = capture_current_face_image()

    if face_image is None:
        snapshot = get_latest_face_snapshot()
        face_image = snapshot["frame"]

    result = analyze_emotion_with_openai(
        face_image=face_image,
        transcript=transcript,
        interaction_language=interaction_language,
        user_gender=user_gender,
        user_age_group=user_age_group,
        hume_voice_emotion=hume_emotion
    )

    print("[INTERACTION] Result:", result)
    return result


def ask_user_yes_no(question_text, interaction_language="ar"):
    robot_say(question_text, interaction_language)

    if not detect_voice():
        return False

    audio_path = record_voice("yes_no_answer.wav", seconds=4)
    answer = transcribe_audio(audio_path, preferred_language=interaction_language).lower()

    yes_words = ["yes", "yeah", "yep", "sure", "stop", "اي", "إي", "نعم", "خلص", "وقف"]
    no_words = ["no", "nope", "continue", "لا", "كمل", "كمّل"]

    if any(word in answer for word in yes_words):
        return True

    if any(word in answer for word in no_words):
        return False

    return False


def start_robot_interaction(user_id=None):
    """
    Full robot emotional interaction loop.
    Keeps interacting while emotional score is less than 6,
    for up to 4 attempts.
    """

    print(f"[INTERACTION] Robot Interaction Started with approved user: {user_id}")

    user_data = get_user_data_from_supabase(user_id)
    interaction_language = user_data.get("preferred_language", "ar")
    user_gender = user_data.get("gender", "male")
    user_age_group = user_data.get("age_group", "adult")

    max_attempts = 4
    previous_score = None

    for loop_number in range(1, max_attempts + 1):

        result = run_single_emotion_loop(
            loop_number=loop_number,
            interaction_language=interaction_language,
            user_gender=user_gender,
            user_age_group=user_age_group
        )

        current_score = result.get("score", 5)

        robot_say(result["response_text"], interaction_language)

        if current_score >= 6 or (
            previous_score is not None and current_score > previous_score
        ):
            if interaction_language == "en":
                improved_text = "Seems that you got better. Would you like to stop the conversation?"
            else:
                if user_gender == "female":
                    improved_text = "مبيّن إنك صرتِ أحسن. بتحبّي نوقف الحديث؟"
                else:
                    improved_text = "شكلك إنك صرت أحسن. بتحب نوقف الحديث؟"

            wants_to_stop = ask_user_yes_no(
                improved_text,
                interaction_language
            )

            if wants_to_stop:
                print("[INTERACTION] User chose to stop.")
                return
            else:
                print("[INTERACTION] User chose to continue.")

        if current_score >= 6:
            print("[INTERACTION] User emotional status is good enough.")
            return

        previous_score = current_score

        if loop_number < max_attempts:
            print("[INTERACTION] Waiting before next loop...")
            time.sleep(3)

    if interaction_language == "en":
        robot_say(
            "It may help to talk to someone you trust. You do not have to handle this alone.",
            "en"
        )
    else:
        if user_gender == "female":
            robot_say(
                "يمكن يساعدِك تحكي مع شخص قريب منك وبتوثقي فيه. أوقات مجرد إنو حدا يسمعِك بيخفّف عنِك كتير.",
                "ar"
            )
        else:
            robot_say(
                "يمكن ترتاح أكتر إذا شاركت اللي بقلبك مع حدا بتحس معو بالراحة والأمان.",
                "ar"
            )

    print("[INTERACTION] Max attempts reached. Suggested talking to someone.")
    return


def get_latest_face_snapshot():
    """Safely copy the latest frame and face information from the detection thread."""
    with face_state_lock:
        frame_copy = latest_frame.copy() if latest_frame is not None else None
        return {
            "face_detected": latest_face_detected,
            "frame": frame_copy,
            "bbox": latest_face_bbox,
            "face_area_ratio": latest_face_area_ratio,
            "face_time": latest_face_time,
        }


def user_is_far(face_area_ratio):
    """
    Decide whether the robot should move closer.
    Uses face size and sonar distance when available.
    """
    face_is_small = face_area_ratio < FACE_SMALL_AREA_RATIO

    raw_distance = sonar.getDistance()
    distance_cm = None
    if raw_distance is not None:
        distance_cm = raw_distance / 10.0

    sonar_says_far = distance_cm is not None and distance_cm > SAFE_STOP_DISTANCE_CM

    if distance_cm is not None:
        print(f"[ROBOT SEARCH] Face area ratio={face_area_ratio:.3f}, distance={distance_cm:.1f} cm")
    else:
        print(f"[ROBOT SEARCH] Face area ratio={face_area_ratio:.3f}, distance unavailable")

    return face_is_small or sonar_says_far


def set_zoom_factor(value):
    global current_zoom_factor
    current_zoom_factor = value
    print(f"[CAMERA] Zoom set to {current_zoom_factor}")


def reset_search_view(AK):
    print("[SEARCH] Resetting zoom and arm position...")

    set_zoom_factor(DEFAULT_ZOOM_FACTOR)

    AK.setPitchRangeMoving(
        SEARCH_CAMERA_POSITION,
        0,
        -90,
        90,
        1000
    )

    time.sleep(1)


def get_latest_body_snapshot():
    with face_state_lock:
        frame_copy = latest_frame.copy() if latest_frame is not None else None
        return {
            "body_detected": latest_body_detected,
            "frame": frame_copy,
            "body_time": latest_body_time,
        }


def raise_arm_until_face_detected(AK):
    print("[SEARCH] Body detected. Raising arm until face is found...")

    x, y, z = SEARCH_CAMERA_POSITION

    for new_z in range(z, MAX_CAMERA_Z + 1, ARM_RAISE_STEP):
        AK.setPitchRangeMoving(
            (x, y, new_z),
            0,
            -90,
            90,
            600
        )

        time.sleep(ARM_RAISE_WAIT)

        snapshot = get_latest_face_snapshot()

        if snapshot["face_detected"]:
            print("[SEARCH] Face detected while raising arm.")
            return snapshot

    print("[SEARCH] No face detected after raising arm.")
    return None


def robot_search_loop(AK):
    global robot_search_active, running

    robot_search_active = True
    print("[ROBOT SEARCH] Robot Search started.")

    reset_search_view(AK)

    while running and robot_search_active:
        rotate_robot_search_step()
        stop_robot(AK)

        print(f"[ROBOT SEARCH] Stopped. Searching for human body for {BODY_CHECK_SECONDS}s...")

        wait_start = time.time()
        body_seen = False

        while running and (time.time() - wait_start) < BODY_CHECK_SECONDS:
            body_snapshot = get_latest_body_snapshot()

            if body_snapshot["body_detected"]:
                body_seen = True
                break

            time.sleep(0.1)

        if not body_seen:
            print("[ROBOT SEARCH] No human body detected. Continuing rotation.")
            continue

        saved_zoom = current_zoom_factor

        face_snapshot = raise_arm_until_face_detected(AK)

        if face_snapshot is None or not face_snapshot["face_detected"]:
            print("[ROBOT SEARCH] Body found but no face detected. Resetting search view.")
            set_zoom_factor(saved_zoom)
            reset_search_view(AK)
            continue

        if face_snapshot["face_area_ratio"] < FACE_SMALL_AREA_RATIO:
            print("[ROBOT SEARCH] Face is small. Zooming slightly.")
            set_zoom_factor(FACE_ZOOM_FACTOR)
            time.sleep(1)

        print(f"[ROBOT SEARCH] Waiting {FACE_STABILIZE_SECONDS}s before capture...")
        time.sleep(FACE_STABILIZE_SECONDS)

        snapshot = get_latest_face_snapshot()

        if not snapshot["face_detected"]:
            print("[ROBOT SEARCH] Face disappeared. Resetting search view.")
            set_zoom_factor(saved_zoom)
            reset_search_view(AK)
            continue

        face_image = crop_face_image(snapshot["frame"], snapshot["bbox"])

        if face_image is None:
            print("[ROBOT SEARCH] Could not crop face image. Resetting search view.")
            set_zoom_factor(saved_zoom)
            reset_search_view(AK)
            continue

        cv2.imwrite("latest_captured_face.jpg", face_image)

        embedding = extract_face_embedding(face_image)
        match_found, user_id, approved = compare_with_registered_encodings(embedding)

        if match_found and approved:
            print(f"[ROBOT SEARCH] Approved user matched: {user_id}")

            move_toward_user_until_close()

            greet_user(user_id)
            start_robot_interaction(user_id)

            robot_search_active = False
            break

        print("[ROBOT SEARCH] Person is not an approved registered user. Resetting and continuing search.")
        set_zoom_factor(saved_zoom)
        reset_search_view(AK)
        continue

    print("[ROBOT SEARCH] Robot Search stopped.")


def obstacle_avoidance_loop(threshold=OBSTACLE_THRESHOLD_CM):
    global obstacle_avoidance_active, running

    print("[STEP 4] Obstacle avoidance activated.")

    while running and obstacle_avoidance_active:
        raw_distance = sonar.getDistance()

        if raw_distance is None:
            print("[WARNING] No distance reading.")
        else:
            # MasterPi sonar usually returns distance in mm, so convert to cm
            distance = raw_distance / 10.0
            print("[SONAR] Distance:", distance, "cm")

            if distance < threshold:
                print("[OBSTACLE] Obstacle detected! Robot should stop/avoid.")
                # Add motor stop/avoid code here when ready.
                # Example:
                # stop_robot(AK)
                # turn_robot()
            else:
                print("[CLEAR] Path is clear.")

        time.sleep(0.3)

    print("[STEP 4] Obstacle avoidance stopped.")


def start_obstacle_avoidance(threshold=OBSTACLE_THRESHOLD_CM):
    global obstacle_avoidance_active

    if obstacle_avoidance_active:
        print("[INFO] Obstacle avoidance already running.")
        return None

    obstacle_avoidance_active = True

    obstacle_thread = threading.Thread(
        target=obstacle_avoidance_loop,
        args=(threshold,),
        daemon=True
    )
    obstacle_thread.start()
    return obstacle_thread


def stop_obstacle_avoidance():
    global obstacle_avoidance_active
    obstacle_avoidance_active = False


def stop_robot_search():
    global robot_search_active
    robot_search_active = False


def face_detection_loop():
    global running
    global latest_frame, latest_face_detected, latest_face_bbox
    global latest_face_area_ratio, latest_face_time
    global latest_body_detected, latest_body_time

    print("[STEP 3] Starting camera stream and MediaPipe face detection...")

    cap = cv2.VideoCapture(CAMERA_STREAM_URL)

    if not cap.isOpened():
        print("[ERROR] Could not open camera stream.")
        print("[ERROR] Check CAMERA_STREAM_URL:", CAMERA_STREAM_URL)
        running = False
        return

    mp_face_detection = mp.solutions.face_detection
    mp_pose = mp.solutions.pose

    with mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.6
    ) as face_detection, mp_pose.Pose(
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
    ) as pose_detection:

        print("[STEP 3] Camera and MediaPipe face detection are running.")

        while running:
            ret, frame = cap.read()

            if not ret or frame is None:
                print("[WARNING] Failed to read frame from camera.")
                time.sleep(0.1)
                continue

            # -----------------------------
            # Digital zoom
            # -----------------------------
            zoom_factor = current_zoom_factor

            h, w = frame.shape[:2]

            new_w = int(w / zoom_factor)
            new_h = int(h / zoom_factor)

            x1 = (w - new_w) // 2
            y1 = (h - new_h) // 2
            x2 = x1 + new_w
            y2 = y1 + new_h

            frame = frame[y1:y2, x1:x2]
            frame = cv2.resize(frame, (w, h))

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            pose_results = pose_detection.process(rgb_frame)

            body_detected = False

            if pose_results.pose_landmarks:
                body_detected = True
                print("[INFO] Human body detected")

            # Run face detection
            results = face_detection.process(rgb_frame)

            detected = False
            selected_bbox = None
            selected_area_ratio = 0.0

            # If face detected
            if results.detections:
                detected = True
                print("[INFO] Face detected")

                h, w, _ = frame.shape

                # Choose the largest detected face for Robot Search
                largest_area = 0

                for detection in results.detections:
                    box = detection.location_data.relative_bounding_box

                    x = int(box.xmin * w)
                    y = int(box.ymin * h)
                    box_w = int(box.width * w)
                    box_h = int(box.height * h)

                    area = max(0, box_w) * max(0, box_h)
                    if area > largest_area:
                        largest_area = area
                        selected_bbox = (x, y, box_w, box_h)
                        selected_area_ratio = area / float(w * h)

                    # Draw rectangle around face
                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x + box_w, y + box_h),
                        (0, 255, 0),
                        2
                    )

            # Update shared state for robot_search_loop
            with face_state_lock:
                latest_frame = frame.copy()
                latest_face_detected = detected
                latest_face_bbox = selected_bbox
                latest_face_area_ratio = selected_area_ratio
                latest_face_time = time.time()

                latest_body_detected = body_detected
                latest_body_time = time.time()

            # Show camera stream
            cv2.imshow(
                "MasterPi Camera + Face Detection",
                frame
            )

            # Press q inside the camera window to quit safely
            if cv2.waitKey(1) & 0xFF == ord("q"):
                running = False
                break

    cap.release()
    cv2.destroyAllWindows()

    print("[STEP 3] Camera and face detection stopped.")


def main():
    global running

    face_thread = None
    obstacle_thread = None
    search_thread = None

    try:
        AK = start_robot()
        move_camera_to_person_view(AK)

        face_thread = threading.Thread(target=face_detection_loop, daemon=True)
        face_thread.start()

        obstacle_thread = start_obstacle_avoidance(threshold=OBSTACLE_THRESHOLD_CM)

        search_thread = threading.Thread(target=robot_search_loop, args=(AK,), daemon=True)
        search_thread.start()

        print("[DONE] Combined test is running.")
        print("Arm adjusted, camera active, face detection active, obstacle avoidance active, robot search active.")
        print("Press Ctrl+C or press q in the camera window to stop.")

        while running:
            time.sleep(1)

    except KeyboardInterrupt:
        print("\n[STOP] Program interrupted.")

    finally:
        running = False
        stop_obstacle_avoidance()
        stop_robot_search()

        if face_thread is not None:
            face_thread.join(timeout=1)

        if obstacle_thread is not None:
            obstacle_thread.join(timeout=1)

        if search_thread is not None:
            search_thread.join(timeout=1)

        print("[EXIT] Program closed safely.")


if __name__ == "__main__":
    main()
