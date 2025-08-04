import pandas as pd
from paddleocr import PaddleOCR
from pathlib import Path
from tqdm import tqdm  

# Initialize PaddleOCR once to avoid reinitializing for each dataset
ocr_reader = PaddleOCR(use_angle_cls=True, lang="en", use_gpu=True)

def extract_text(image_file, ocr_reader):
    """
    Extracts text from an image using PaddleOCR.

    Args:
        image_file (str): Path to the image file.
        ocr_reader (PaddleOCR): Initialized PaddleOCR reader.

    Returns:
        str: Extracted text.
    """
    result = ocr_reader.ocr(image_file, cls=True)
    text = ''

    for idx in range(len(result)):
        res = result[idx]
        if res:
            for line in res:
                text += line[1][0] + ' '
    return text.strip()

def process_dataset(dataset, ocr_reader):
    """
    Processes a single dataset to extract text from keyframes.

    Args:
        dataset (str): Name of the dataset.
        ocr_reader (PaddleOCR): Initialized PaddleOCR reader.
    """
    print(f"\nProcessing dataset: {dataset}")

    # Define paths for the current dataset
    dataset_path = Path(f'data/{dataset}')
    keyframes_path = dataset_path / 'keyframes_10'
    data_json_path = dataset_path / 'data.jsonl'
    output_path = dataset_path / 'key_frames_text.jsonl'

    # Check if necessary paths exist
    if not data_json_path.exists():
        print(f"Data file {data_json_path} does not exist. Skipping dataset {dataset}.")
        return
    if not keyframes_path.exists():
        print(f"Keyframes path {keyframes_path} does not exist. Skipping dataset {dataset}.")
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
        except Exception as e:
            print(f"Error reading {output_path}: {e}. Creating a new DataFrame.")
            output_df = pd.DataFrame(columns=['vid', 'text'])
    else:
        output_df = pd.DataFrame(columns=['vid', 'text'])

    # Iterate over each video in the dataset
    for index, row in tqdm(data_df.iterrows(), total=data_df.shape[0], desc=f"Processing videos in {dataset}"):
        vid = row['vid']
        
        # Skip if vid is already processed
        if vid in output_df['vid'].values:
            continue

        keyframes_sub_path = keyframes_path / vid

        if not keyframes_sub_path.exists():
            print(f"Keyframes directory {keyframes_sub_path} does not exist for video {vid}. Skipping.")
            continue

        # Initialize list to hold text from each keyframe
        text_list = []

        # Iterate over each keyframe image
        for frame_path in keyframes_sub_path.glob('*.jpg'):
            frame_path_str = str(frame_path)
            try:
                text = extract_text(frame_path_str, ocr_reader)
                text_list.append(text)
            except Exception as e:
                print(f"Error extracting text from {frame_path_str}: {e}")
                text_list.append("")  # Append empty string on failure

        # Add the extracted texts to the output DataFrame
        new_entry = pd.DataFrame({'vid': [vid], 'text': [text_list]})
        output_df = pd.concat([output_df, new_entry], ignore_index=True)

        # Save the updated DataFrame to the output file
        try:
            output_df.to_json(output_path, orient='records', lines=True)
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
    process_dataset(dataset, ocr_reader)

print("\nAll datasets processed successfully.")