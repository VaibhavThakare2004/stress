import sounddevice as sd
from scipy.io.wavfile import write

# Set the duration of the recording in seconds
DURATION = 30 

# Set the sample rate (e.g., 44100 Hz for CD quality)
SAMPLE_RATE = 44100

def record_and_save_audio(filename='output.wav', duration=DURATION, sample_rate=SAMPLE_RATE):
    """
    Records audio for a specified duration and saves it as a WAV file.

    Args:
        filename (str): The name of the output WAV file.
        duration (int): The duration of the recording in seconds.
        sample_rate (int): The sample rate of the recording.
    """
    print(f"Recording for {duration} seconds... 🎧")

    # Record the audio using sounddevice
    recording = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=2, dtype='int16')
    sd.wait()  # Wait until the recording is finished

    print("Recording finished. Saving file... 💾")

    # Save the recorded data to a WAV file
    write(filename, sample_rate, recording)

    print(f"Audio saved as {filename}")

if __name__ == "__main__":
    record_and_save_audio()