#! /bin/bash

python preprocess/extract_audio.py # extract audio
python preprocess/extract_key_frames/extract_10_key_frames.py # extract 10 key frames
python preprocess/extract_key_frames/extract_32_frames.py # extract 32 key frames
python preprocess/extract_key_frames/make_ocr_key_frames.py # generate ocr for each frames
python preprocess/extract_key_frames/make_transcript_key_frames.py # generate transcript for each frames
python preprocess/extract_fea_video/extract_audio_feature.py    # extract audio feature
python preprocess/extract_fea_video/extract_video_image_feature.py  # extract video image feature
python preprocess/extract_fea_video/extract_video_text_feature.py   # extract video text feature
python preprocess/extract_fea_image/extract_pair_image_feature.py   # extract pair image feature
python preprocess/extract_fea_image/extract_pair_text_feature.py    # extract pair text feature