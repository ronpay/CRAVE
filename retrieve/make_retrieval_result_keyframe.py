import pandas as pd
import json
from pathlib import Path
import torch
import numpy as np
from tqdm import tqdm


def compute_combined_similarities_multiquery(
    query_ids, base_ids, query_features_list, base_features_list, labels_dict, topk=100, batch_size=100
):
    """
    Calculate the top-k most similar base items for each query, retrieving top-k items separately for each label (0 and 1).

    Args:
        query_ids (list): List of query IDs.
        base_ids (list): List of base item IDs.
        query_features_list (list of dict): Each element corresponds to a modality, dictionary format {id: np.array}.
        base_features_list (list of dict): Each element corresponds to a modality, dictionary format {id: np.array}.
        labels_dict (dict): Dictionary mapping base item IDs to labels (0 or 1).
        topk (int): Number of top-k similar base items to retrieve per label.
        batch_size (int): Number of queries to process per batch.

    Returns:
        list: Contains retrieval results for each query, separated by labels.
    """
    modalities_weight = [1., 1.]
    num_modalities = len(query_features_list)
    assert num_modalities == len(base_features_list), "Number of modalities must match between query and base items."

    # Filter query and base IDs to ensure they exist in all modalities
    for q_feat in query_features_list:
        query_ids = [id for id in query_ids if id in q_feat]
    for b_feat in base_features_list:
        base_ids = [id for id in base_ids if id in b_feat]

    # Reassign filtered IDs
    query_ids_filtered = query_ids
    base_ids_filtered = base_ids

    num_queries = len(query_ids_filtered)
    num_bases = len(base_ids_filtered)

    # Build feature arrays for each modality
    # Query features: shape (num_queries, 10, fea_dim) for each modality
    # Base features: shape (num_bases, fea_dim) for each modality
    query_vectors_list = [
        np.array([q_feat[qid] for qid in query_ids_filtered]) for q_feat in query_features_list
    ]  # Each element shape: (num_queries, 10, fea_dim)
    base_vectors_list = [
        np.array([b_feat[bid] for bid in base_ids_filtered]) for b_feat in base_features_list
    ]  # Each element shape: (num_bases, fea_dim)

    # Normalize features if not already normalized
    for i in range(num_modalities):
        # Normalize query features: (num_queries, 10, fea_dim)
        norms = np.linalg.norm(query_vectors_list[i], axis=2, keepdims=True)
        norms[norms == 0] = 1  # Prevent division by zero
        query_vectors_list[i] = query_vectors_list[i] / norms

        # Normalize base features: (num_bases, fea_dim)
        base_norms = np.linalg.norm(base_vectors_list[i], axis=1, keepdims=True)
        base_norms[base_norms == 0] = 1  # Prevent division by zero
        base_vectors_list[i] = base_vectors_list[i] / base_norms

    # Pre-compute label indices
    label_1_indices = [idx for idx, bid in enumerate(base_ids_filtered) if labels_dict.get(bid, 0) == 1]
    label_0_indices = [idx for idx, bid in enumerate(base_ids_filtered) if labels_dict.get(bid, 0) == 0]

    results = []

    # Process queries in batches
    for batch_start in tqdm(range(0, num_queries, batch_size), desc="Processing batches"):
        batch_end = min(batch_start + batch_size, num_queries)
        batch_ids = query_ids_filtered[batch_start:batch_end]
        current_batch_size = len(batch_ids)

        # Initialize combined similarity matrix: (current_batch_size, num_bases)
        combined_sims = np.zeros((current_batch_size, num_bases), dtype=np.float32)

        # Calculate and accumulate similarities for each modality
        for m in range(num_modalities):
            # Get query features for current modality: (current_batch_size, 10, fea_dim)
            batch_query = query_vectors_list[m][batch_start:batch_end]  # (batch_size, 10, fea_dim)

            # Get base features for current modality: (fea_dim, num_bases)
            base_features = base_vectors_list[m].T  # (fea_dim, num_bases)

            # Reshape query features to (batch_size * 10, fea_dim)
            batch_query_reshaped = batch_query.reshape(-1, batch_query.shape[-1])  # (batch_size * 10, fea_dim)

            # Calculate cosine similarity: (batch_size * 10, num_bases)
            sims = np.dot(batch_query_reshaped, base_features)  # Direct dot product is cosine similarity since features are normalized

            # Reshape to (batch_size, 10, num_bases)
            sims = sims.reshape(current_batch_size, 10, num_bases)

            # Aggregate similarities of 10 feature vectors (take maximum)
            aggregated_sims = np.max(sims, axis=1)  # (batch_size, num_bases)

            # Accumulate similarities
            combined_sims += aggregated_sims * modalities_weight[m]

        # Average similarities across modalities
        combined_sims /= num_modalities  # (batch_size, num_bases)

        # Retrieve top-k base items for each label per query
        for q_idx in range(current_batch_size):
            query_id = batch_ids[q_idx]
            sim_scores = combined_sims[q_idx]  # (num_bases,)

            # Similarities for label 0
            sim_label_0 = sim_scores[label_0_indices]
            # Similarities for label 1
            sim_label_1 = sim_scores[label_1_indices]

            # Get top-k for label 0
            if len(sim_label_0) > 0:
                current_topk_0 = min(topk, len(sim_label_0))
                topk_indices_0 = np.argpartition(-sim_label_0, current_topk_0 - 1)[:current_topk_0]
                sorted_topk_indices_0 = topk_indices_0[np.argsort(-sim_label_0[topk_indices_0])]
                results_0 = [{
                    "vid": base_ids_filtered[label_0_indices[idx]],
                    "similarity": float(sim_label_0[idx])
                } for idx in sorted_topk_indices_0]
            else:
                results_0 = []

            # Get top-k for label 1
            if len(sim_label_1) > 0:
                current_topk_1 = min(topk, len(sim_label_1))
                topk_indices_1 = np.argpartition(-sim_label_1, current_topk_1 - 1)[:current_topk_1]
                sorted_topk_indices_1 = topk_indices_1[np.argsort(-sim_label_1[topk_indices_1])]
                results_1 = [{
                    "vid": base_ids_filtered[label_1_indices[idx]],
                    "similarity": float(sim_label_1[idx])
                } for idx in sorted_topk_indices_1]
            else:
                results_1 = []

            results.append({
                'vid': query_id,
                'similarities': [
                    {'vid': [r['vid'] for r in results_0], 'sim': [r['similarity'] for r in results_0]},
                    {'vid': [r['vid'] for r in results_1], 'sim': [r['similarity'] for r in results_1]}
                ]
            })

    return results


def process_config(config):
    """
    Process each configuration by loading features, computing similarities, and saving results.

    Args:
        config (list): Configuration list, each config is [base_name, target_name].
    """
    for base_name, target_name in config:
        print(f'Processing configuration: Base = {base_name}, Target = {target_name}')

        # Dataset paths
        base_dataset = Path('data') / base_name
        target_dataset = Path('data') / target_name

        # Load features
        # Assuming multiple modalities (e.g., text and image)
        base_text_fea = torch.load(base_dataset / 'fea/retrieval' / 'clip_text_features.pt', map_location='cpu')
        base_image_fea = torch.load(base_dataset / 'fea/retrieval' / 'clip_image_features.pt', map_location='cpu')
        # Load more modalities if needed
        # base_combine_fea = torch.load(base_dataset / 'fea' / 'clip_combine_features.pt', map_location='cpu')

        target_text_fea = torch.load(target_dataset / 'fea/retrieval' / 'clip_text_features.pt', map_location='cpu')
        target_image_fea = torch.load(target_dataset / 'fea/retrieval' / 'clip_image_features.pt', map_location='cpu')
        # Load more modalities if needed
        # target_combine_fea = torch.load(target_dataset / 'fea/retrieval' / 'clip_combine_features.pt', map_location='cpu')

        # Check feature shapes (optional)
        print("Shape of the first item in base_text_fea:", next(iter(base_text_fea.values())).shape)
        print("Shape of the first item in base_image_fea:", next(iter(base_image_fea.values())).shape)
        print("Shape of the first item in target_text_fea:", next(iter(target_text_fea.values())).shape)
        print("Shape of the first item in target_image_fea:", next(iter(target_image_fea.values())).shape)

        # Print first ID and its type (optional)
        first_base_text_id = next(iter(base_text_fea.keys()))
        print("First base_text_fea ID:", first_base_text_id)
        print("Type of base_text_fea keys:", type(first_base_text_id))

        # Get all query and base item IDs
        all_vids = list(target_text_fea.keys())
        base_vids = list(base_text_fea.keys())
        if len(base_vids) > 0:
            base_id_type = type(base_vids[0])
            print("Type of base_text_fea keys:", base_id_type)
        else:
            print("No base IDs found.")
            continue

        # Load base item labels
        labels_path = base_dataset / 'label.jsonl'
        if not labels_path.exists():
            print(f"Labels file not found at {labels_path}. Skipping this configuration.")
            continue

        # Load labels based on base item ID type
        if base_id_type is str:
            base_labels = pd.read_json(labels_path, lines=True, dtype={'id': str})
        else:
            # Assume integer IDs
            base_labels = pd.read_json(labels_path, lines=True)
            base_labels['id'] = base_labels['id'].astype(base_id_type)

        base_labels_dict = base_labels.set_index('id')['label'].to_dict()

        # Merge label dictionaries (if multiple label sources)
        labels_dict = {**base_labels_dict}
        # Merge more label sources if needed
        # labels_dict.update(another_labels_dict)

        # Validate label assignment
        missing_labels = [bid for bid in base_vids if bid not in labels_dict]
        if missing_labels:
            print(f"Warning: {len(missing_labels)} base items are missing labels. They will be assigned to label 0 by default.")

        # Define modalities to combine (e.g., text and image)
        # Ensure consistent order between query_features_list and base_features_list
        query_features_list = [target_text_fea, target_image_fea]
        base_features_list = [base_text_fea, base_image_fea]
        # Add more modalities if needed
        # query_features_list.append(target_combine_fea)
        # base_features_list.append(base_combine_fea)

        # Define output file
        output_file = 'combined_modal.jsonl'

        print(f'Processing combined retrieval for {output_file.split(".")[0]}')

        # Compute combined similarities
        result = compute_combined_similarities_multiquery(
            query_ids=all_vids,
            base_ids=base_vids,
            query_features_list=query_features_list,
            base_features_list=base_features_list,
            labels_dict=labels_dict,
            topk=100,
            batch_size=100  # Adjust based on memory availability
        )

        # Save results
        output_path = target_dataset / 'retrieve' / base_name / output_file
        # Create directory if it doesn't exist
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            for item in result:
                f.write(json.dumps(item) + '\n')

        print(f'Results saved to {output_path}')
        print('----------------------------')


if __name__ == "__main__":
    config = [
        ['FHM', 'HateMM'],
        ['FHM', 'MHClipEN'],
        ['Fakeddit', 'FakeTT'],
        ['Fakeddit', 'FVC'],
    ]
    process_config(config)