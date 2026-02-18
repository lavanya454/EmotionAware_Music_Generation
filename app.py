import streamlit as st
from emotion_detector import detect_emotion
from music_generator import generate_music

st.set_page_config(
    page_title="Emotion Aware Music Generator",
    layout="centered"
)

st.title("🎵 Emotion Aware Adaptive Music Generation")
st.write("Enter a text message. Emotion will be detected automatically.")

# TEXT INPUT instead of emotion dropdown
user_text = st.text_area(
    "Enter your message",
    placeholder="Example: I feel lonely and tired today..."
)

duration = st.slider("Music duration (seconds)", 4, 10, 6)

if st.button("🎶 Generate Music"):
    if not user_text.strip():
        st.warning("Please enter some text.")
    else:
        with st.spinner("Detecting emotion and generating music..."):
            emotion = detect_emotion(user_text)
            music_file = generate_music(emotion, duration)

        st.success(f"Detected Emotion: **{emotion.upper()}**")
        st.audio(music_file)
        st.download_button(
            "⬇ Download Music",
            open(music_file, "rb"),
            file_name=f"{emotion}.wav"
        )
