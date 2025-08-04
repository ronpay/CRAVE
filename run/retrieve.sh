#! /bin/bash

python retrieve/make_image_retrieval_feature.py     # extract image feature for retrieval
python retrieve/make_video_target_feature.py        # extract video feature for retrieval
python retrieve/make_retrieval_result_keyframe.py   # generate retrieval result