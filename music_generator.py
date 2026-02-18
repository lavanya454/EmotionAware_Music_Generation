import torch
import soundfile as sf
import os
from transformers import MusicgenForConditionalGeneration, MusicgenProcessor

# Load model (facebook/musicgen-small is safest for CPU)
MODEL_NAME = "facebook/musicgen-small"

processor = MusicgenProcessor.from_pretrained(MODEL_NAME)
model = MusicgenForConditionalGeneration.from_pretrained(MODEL_NAME)
model.eval()

OUTPUT_DIR = "generated_music"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Emotion → Prompt mapping
PROMPT_MAP = {
    "happy": "happy upbeat energetic pop music with bright melody",
    "sad": "slow emotional sad piano music with soft strings",
    "angry": "intense aggressive rock music with heavy drums",
    "relaxed": "calm relaxing ambient music with smooth pads",
    "fear": "dark suspense horror cinematic music",
    "surprise": "exciting cinematic orchestral music with sudden changes",
    "neutral": "soft background instrumental music",

    "romantic": "romantic love music with gentle piano and violin",
    "nostalgic": "nostalgic emotional music with warm retro feel",
    "hopeful": "uplifting hopeful inspirational music",
    "lonely": "slow lonely emotional music with minimal instruments",
    "peaceful": "peaceful meditation music with nature ambience",
    "motivational": "powerful motivational music with rising energy",
    "dark": "dark moody cinematic music with deep bass",
    "dreamy": "dreamy ambient music with echo and reverb",
    "epic": "epic cinematic trailer music with orchestra and choir",
    "mysterious": "mysterious fantasy music with soft tension"
}


def generate_music(emotion, duration=6):
    prompt = PROMPT_MAP.get(emotion.lower(), "pleasant instrumental music")

    inputs = processor(
        text=[prompt],
        padding=True,
        return_tensors="pt"
    )

    with torch.no_grad():
        audio = model.generate(
            **inputs,
            max_new_tokens=duration * 60  # controls duration
        )

    audio_np = audio[0].cpu().numpy()

    output_path = os.path.join(OUTPUT_DIR, f"{emotion}.wav")

    # ✅ CORRECT audio saving (FIXES struct.error)
    sf.write(
        output_path,
        audio_np.T,
        samplerate=model.config.audio_encoder.sampling_rate
    )

    return output_path
