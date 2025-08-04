import pandas as pd
from pathlib import Path
from tqdm import tqdm
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import torch
import subprocess
import re
import json
import jieba
from jieba import analyse
import warnings

# Suppress specific warning by matching its message
warnings.filterwarnings("ignore", message="The input name `inputs` is deprecated. Please make sure to use `input_features` instead.")

# Initialize the Whisper ASR model and processor once to avoid redundant loading
def initialize_asr_model():
    """
    Initializes the Whisper ASR model and processor.

    Returns:
        pipeline: Hugging Face pipeline for automatic speech recognition.
        torch.device: The device being used (CPU or CUDA).
    """
    model_id = "openai/whisper-large-v3"
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    print("Loading ASR model...")
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, 
        torch_dtype=torch_dtype, 
        low_cpu_mem_usage=True, 
        attn_implementation="flash_attention_2" if torch.cuda.is_available() else "sdpa"
    )
    model.to(device)

    processor = AutoProcessor.from_pretrained(model_id)

    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        chunk_length_s=30,
        return_timestamps=True,  # Ensure timestamps are returned
        torch_dtype=torch_dtype,
        device=device,
    )
    print("ASR model loaded successfully.")
    return pipe, device

# Initialize the ASR pipeline
pipe, device = initialize_asr_model()

def transcribe_audio(audio_file, pipe):
    """
    Transcribes an audio file and returns the transcription result containing text and timestamps.

    Args:
        audio_file (str): Path to the audio file.
        pipe (pipeline): Hugging Face ASR pipeline.

    Returns:
        dict or None: Transcription result with 'text' and 'chunks', or None if an error occurs.
    """
    try:
        result = pipe(audio_file)
        return result  # Contains 'text' and 'chunks' with timestamps
    except Exception as e:
        print(f"Error transcribing {audio_file}: {e}")
        return None

def get_text_by_timestamp(transcription_result, start_time, end_time):
    """
    Extracts text from the transcription result based on a specified time range.

    Args:
        transcription_result (dict): Transcription result containing 'chunks'.
        start_time (float): Start time in seconds.
        end_time (float): End time in seconds.

    Returns:
        str: Concatenated text within the specified time range.
    """
    if transcription_result is None:
        return ""
    
    chunks = transcription_result.get('chunks', [])
    texts = []
    for chunk in chunks:
        chunk_start = chunk['timestamp'][0] if chunk['timestamp'][0] is not None else 0.0
        chunk_end = chunk['timestamp'][1] if chunk['timestamp'][1] is not None else 10000.0
        if chunk_end >= start_time and chunk_start <= end_time:
            texts.append(chunk['text'])
    return ' '.join(texts).strip()

def get_complete_sentences(text):
    """
    Splits the text into complete sentences based on English punctuation.

    Args:
        text (str): Input text.

    Returns:
        list: List of complete sentences.
    """
    sentences = re.split(r'(?<=[.!?])', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences

def extract_keywords(text, topK=5):
    """
    Extracts keywords from the text using Jieba's TextRank algorithm.

    Args:
        text (str): Input text.
        topK (int): Number of top keywords to extract.

    Returns:
        list: List of extracted keywords.
    """
    keywords = analyse.textrank(text, topK=topK, withWeight=False)
    return keywords

def process_text(text):
    """
    Processes the extracted text to ensure sentence completeness and extract keywords.

    Args:
        text (str): Input text.

    Returns:
        dict: Dictionary containing 'full_text' and 'keywords'.
    """
    sentences = get_complete_sentences(text)
    full_text = ' '.join(sentences)
    keywords = extract_keywords(full_text)  # Optional: Remove if not needed
    return {
        'full_text': full_text,
        'keywords': keywords  # Optional: Remove if not needed
    }

def get_audio_duration(audio_path):
    """
    Retrieves the duration of an audio file in seconds using ffprobe.

    Args:
        audio_path (str): Path to the audio file.

    Returns:
        float or None: Duration in seconds, or None if an error occurs.
    """
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration", "-of",
             "default=noprint_wrappers=1:nokey=1", audio_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT
        )
        duration = float(result.stdout)
        return duration
    except Exception as e:
        print(f"Error getting duration for {audio_path}: {e}")
        return None

def process_dataset(dataset, pipe, device):
    """
    Processes a single dataset to extract transcribed text from keyframes.

    Args:
        dataset (str): Name of the dataset.
        pipe (pipeline): Hugging Face ASR pipeline.
        device (torch.device): The device being used (CPU or CUDA).
    """
    print(f"\nProcessing dataset: {dataset}")

    # Define paths for the current dataset
    dataset_path = Path(f'data/{dataset}')
    keyframes_path = dataset_path / 'keyframes_10'
    audio_path = dataset_path / 'audios'
    data_json_path = dataset_path / 'data.jsonl'
    output_path = dataset_path / 'key_frames_transcript_text.jsonl'

    # Check if necessary paths exist
    if not data_json_path.exists():
        print(f"Data file {data_json_path} does not exist. Skipping dataset {dataset}.")
        return
    if not keyframes_path.exists():
        print(f"Keyframes path {keyframes_path} does not exist. Skipping dataset {dataset}.")
        return
    if not audio_path.exists():
        print(f"Audio path {audio_path} does not exist. Skipping dataset {dataset}.")
        return

    # Load the data.jsonl file
    try:
        data_df = pd.read_json(data_json_path, lines=True, dtype={'vid': str})
    except Exception as e:
        print(f"Error reading {data_json_path}: {e}. Skipping dataset {dataset}.")
        return

    # Load existing output if available
    if output_path.exists():
        try:
            output_df = pd.read_json(output_path, lines=True)
            print(f"Loaded existing output from {output_path}.")
        except Exception as e:
            print(f"Error reading {output_path}: {e}. Creating a new DataFrame.")
            output_df = pd.DataFrame(columns=['vid', 'text'])
    else:
        output_df = pd.DataFrame(columns=['vid', 'text'])

    # Get all video IDs
    video_ids = data_df['vid'].unique()
    print(f"Found {len(video_ids)} videos in dataset {dataset}.")

    # Iterate over each video in the dataset
    for index, vid in tqdm(enumerate(video_ids), total=len(video_ids), desc=f"Processing videos in {dataset}"):
        # Skip if vid is already processed
        if vid in output_df['vid'].values:
            continue

        audio_file = audio_path / f'{vid}.wav'

        # Check if audio file exists
        if not audio_file.exists():
            print(f"Audio file {audio_file} does not exist. Skipping video {vid}.")
            continue

        # Get audio duration
        video_duration = get_audio_duration(str(audio_file))
        if video_duration is None:
            print(f"Could not retrieve duration for {audio_file}. Skipping video {vid}.")
            continue

        keyframes_sub_path = keyframes_path / vid

        # Check if keyframes path exists
        if not keyframes_sub_path.exists():
            print(f"Keyframes path {keyframes_sub_path} does not exist for video {vid}. Skipping.")
            continue

        # Transcribe audio
        transcription_result = transcribe_audio(str(audio_file), pipe)
        if transcription_result is None:
            print(f"Transcription failed for audio {audio_file}. Skipping video {vid}.")
            continue

        # Extract frame IDs from keyframe filenames
        frame_ids = []
        for frame_path in keyframes_sub_path.glob('*.jpg'):
            # Assume filename format is frame_00x.jpg or similar
            try:
                frame_id_str = frame_path.stem.split('_')[1]
                frame_id = int(frame_id_str)
                frame_ids.append(frame_id)
            except (IndexError, ValueError) as e:
                print(f"Error parsing frame ID from {frame_path}: {e}")
        
        # If frame list is empty, skip
        if not frame_ids:
            print(f"No valid frames found for video {vid}. Skipping.")
            continue

        # Sort frame IDs to ensure order
        frame_ids = sorted(frame_ids)

        # Initialize list to hold text from each keyframe
        text_list = []
        time_window = 5.0  # +/- 5 seconds

        for frame_id in frame_ids:
            # Calculate timestamp for the keyframe in seconds
            timestamp = (frame_id / 32) * video_duration  # Assuming 32 frames per second or similar
            start_time = max(0, timestamp - time_window)
            end_time = min(video_duration, timestamp + time_window)
            extracted_text = get_text_by_timestamp(transcription_result, start_time, end_time)
            
            # Process text to ensure sentence completeness and extract keywords (optional)
            processed = process_text(extracted_text)
            
            # Store the full text; you can also store keywords if needed
            text_list.append(processed['full_text'])
            # If you want to store keywords as well, modify the structure accordingly

        # Add the result to the output DataFrame
        new_entry = pd.DataFrame({'vid': [vid], 'text': [text_list]})
        output_df = pd.concat([output_df, new_entry], ignore_index=True)

        # Periodically save the output to prevent data loss
        if (index + 1) % 10 == 0 or (index + 1) == len(video_ids):
            try:
                output_df.to_json(output_path, orient='records', lines=True, force_ascii=False)
                print(f"Saved progress to {output_path}.")
            except Exception as e:
                print(f"Error saving to {output_path}: {e}")

    print(f"Text extraction completed for dataset: {dataset}")

# Define configurations for multiple datasets
config = [
    ['HateMM'],
    ['MHClipEN'],
    ['FakeTT'],
    ['FVC']
]

# Iterate over each dataset in the config
for cfg in config:
    dataset = cfg[0]
    process_dataset(dataset, pipe, device)

print("\nAll datasets processed successfully.")