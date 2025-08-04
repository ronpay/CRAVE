import os
import subprocess
from tqdm import tqdm

def convert_mp4_to_wav(input_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    mp4_files = [f for f in os.listdir(input_folder) if f.endswith('.mp4')]
    
    unconverted_files = []
    
    for filename in tqdm(mp4_files, desc=""):
        input_path = os.path.join(input_folder, filename)
        output_filename = os.path.splitext(filename)[0] + '.wav'
        output_path = os.path.join(output_folder, output_filename)
        
        if os.path.exists(output_path):
            continue
         
        ffmpeg_command = [
            'ffmpeg',
            '-i', input_path,
            '-acodec', 'pcm_s16le',
            '-ac', '1',
            '-loglevel', 'error',  #  FFmpeg 
            output_path
        ]
        
        try:
            subprocess.run(ffmpeg_command, check=True, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as e:
            print(f'\n {filename} : {e.stderr.decode()}')
            unconverted_files.append(filename)

    if unconverted_files:
        print("\n:")
        for file in unconverted_files:
            print(file)
    else:
        print("\n!")

config = ['FakeTT', 'FVC', 'HateMM', 'MHClipEN']

for dataset in tqdm(config, desc='Processing datasets'):
    input_folder = f'data/{dataset}/videos'
    output_folder = f'data/{dataset}/audios'
    
    convert_mp4_to_wav(input_folder, output_folder)

print("All datasets processed!")