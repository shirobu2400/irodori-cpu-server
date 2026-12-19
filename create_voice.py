import pathlib
import os
import subprocess


TTS_COMMAND = os.getenv("IRODORI_TTS_CMD", "/usr/local/bin/irodori-cpu")


def create_voice_gguf(audio_path: str, save_path: str):
    # irodori-cpu voice me.wav me.voice.gguf
    result = subprocess.run(
        [TTS_COMMAND, "voice", audio_path, save_path],
        capture_output=True,
        text=True,
        check=True,
    )
    return result


if __name__ == "__main__":
    root = pathlib.Path("/voices")
    for audio_path in list(root.rglob("*.wav")):
        save_path = pathlib.Path("/models") / str(str(audio_path.name) + ".gguf")
        results = create_voice_gguf(str(audio_path), str(save_path))
        print(f"{audio_path} to {save_path}, code: {results.returncode}, stdout: {results.stdout}, stderr: {results.stderr}")
