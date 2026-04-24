import torch
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
import os
import dgl.function as fn
import gc
import csv
import warnings

warnings.filterwarnings("ignore", message="TypedStorage is deprecated")

def create_val_mask_from_train(data, node_type, val_ratio=0.2):
    if 'val_mask' in data[node_type]:
        print(f"val_mask already exists for node type '{node_type}'. Operation skipped.")
        return

    train_mask = data[node_type]['train_mask']
    train_indices = train_mask.nonzero(as_tuple=True)[0]

    val_count = int(val_ratio * train_indices.size(0))
    perm = torch.randperm(train_indices.size(0))
    val_indices = train_indices[perm[:val_count]]

    # Create validation mask
    val_mask = torch.zeros_like(train_mask, dtype=torch.bool)
    val_mask[val_indices] = True

    # Update masks
    data[node_type]['val_mask'] = val_mask
    data[node_type]['train_mask'][val_indices] = False

    print(
        f"val_mask created for node type '{node_type}' "
        f"with {val_count} nodes ({val_ratio*100:.1f}% of original train set)."
    )

def print_mask_distribution(data, node_type):
    total_nodes = data[node_type].num_nodes

    def get_mask_stats(mask_name):
        mask = data[node_type][mask_name]
        count = mask.sum().item()
        percent = (count / total_nodes) * 100
        return count, percent

    # Mask distribution
    num_train, train_pct = get_mask_stats('train_mask')
    num_val, val_pct = get_mask_stats('val_mask')
    num_test, test_pct = get_mask_stats('test_mask')

    total_pct = train_pct + val_pct + test_pct

    # Relative proportions
    train_prop = train_pct / total_pct * 100
    val_prop = val_pct / total_pct * 100
    test_prop = test_pct / total_pct * 100

    print(f"--- Mask distribution for node type '{node_type}' ---")
    print(f"Train      : {train_pct:.2f}% ({num_train})")
    print(f"Validation : {val_pct:.2f}% ({num_val})")
    print(f"Test       : {test_pct:.2f}% ({num_test})")

    print(f"--- Relative proportions (normalized to 100%) ---")
    print(f"Train      : {train_prop:.2f}%")
    print(f"Validation : {val_prop:.2f}%")
    print(f"Test       : {test_prop:.2f}%\n")

def generate_metapaths(data, node_type, contains=False, start=False, end=False, min_len=2, max_len=4):
    """
    Generate metapaths from the given PyG heterogeneous data object.

    Parameters:
        data (HeteroData): PyTorch Geometric data object.
        node_type (str): Node type to filter metapaths.
        contains (bool): If True, metapaths must contain 'node_type'.
        start (bool): If True, metapaths must start with 'node_type'.
        end (bool): If True, metapaths must end with 'node_type'.
        min_len (int): Minimum length of the metapaths.
        max_len (int): Maximum length of the metapaths.

    Returns:
        dict: Dictionary of metapaths with abbreviations as keys.
    """

    # Step 1: Construct meta-graph from edge_index_dict
    meta_graph = defaultdict(list)
    for (src, rel, dst) in data.edge_index_dict.keys():
        meta_graph[src].append((rel, dst))

    # Step 2: Iteratively build all possible metapaths
    def build_metapaths_iterative(meta_graph, min_len, max_len):
        paths_by_len = defaultdict(list)

        # Initialize paths of length 1
        for src in meta_graph:
            for rel, dst in meta_graph[src]:
                paths_by_len[1].append([(src, rel, dst)])

        # Extend paths incrementally
        for length in range(2, max_len + 1):
            for path in paths_by_len[length - 1]:
                last_node = path[-1][2]
                for rel, dst in meta_graph.get(last_node, []):
                    paths_by_len[length].append(path + [(last_node, rel, dst)])

        # Collect paths within specified lengths
        all_paths = []
        for length in range(min_len, max_len + 1):
            all_paths.extend(paths_by_len[length])

        return all_paths

    # Step 3: Filter metapaths based on criteria
    def filter_metapaths(metapaths, node_type, contains, start, end):
        filtered = []
        for path in metapaths:
            nodes = [path[0][0]] + [dst for _, _, dst in path]
            if ((not contains or node_type in nodes) and
                (not start or nodes[0] == node_type) and
                (not end or nodes[-1] == node_type)):
                filtered.append(path)
        return filtered

    # Step 4: Create readable abbreviations for metapaths
    def metapath_to_abbr(metapath):
        nodes = [metapath[0][0]] + [dst for _, _, dst in metapath]
        return ''.join(node[0].upper() for node in nodes)

    # Step 5: Build the metapath dictionary
    def build_metapath_dict(metapaths):
        metapath_dict = {}
        for path in metapaths:
            abbr = metapath_to_abbr(path)
            if abbr not in metapath_dict:
                metapath_dict[abbr] = path
        return metapath_dict

    # Execute steps sequentially
    all_metapaths = build_metapaths_iterative(meta_graph, min_len, max_len)
    filtered_metapaths = filter_metapaths(all_metapaths, node_type, contains, start, end)
    return build_metapath_dict(filtered_metapaths)

def plot_attention_evolution(
    epoch_attn_weights,
    best_epoch,
    metapath_labels,
    duration,
    macro_f1,
    micro_f1,
    train_macro_hist,
    val_macro_hist
):
    """
    Plot:
      - attention weight evolution
      - train / validation Macro-F1 evolution
      - summary statistics
    """

    epoch_attn_weights = np.asarray(epoch_attn_weights)
    epochs = np.arange(1, len(epoch_attn_weights) + 1)

    fig, (ax_text, ax_attn, ax_f1) = plt.subplots(
        1, 3,
        figsize=(11, 4),
        gridspec_kw={'width_ratios': [0.8, 1.7, 1.7]}
    )

    # ==================================================
    # Left summary panel
    # ==================================================
    summary_text = f"Best Epoch: $\\mathbf{{{best_epoch}}}$\n"
    summary_text += f"Training time: $\\mathbf{{{duration:.2f}\\ s}}$\n\n"
    summary_text += f"Test Macro-F1: $\\mathbf{{{macro_f1:.4f}}}$\n"
    summary_text += f"Test Micro-F1: $\\mathbf{{{micro_f1:.4f}}}$\n\n"

    best_attn_weights = epoch_attn_weights[best_epoch - 1]
    sorted_idx = np.argsort(best_attn_weights)[::-1]

    summary_text += "Sorted Attention Weights:\n"

    for idx in sorted_idx:
        abbr = metapath_labels[idx]
        weight = best_attn_weights[idx]
        summary_text += f"{abbr}: $\\mathbf{{{weight:.4f}}}$\n"

    ax_text.axis('off')
    ax_text.text(0, 0.5, summary_text, va='center', fontsize=10)

    # ==================================================
    # Attention curves
    # ==================================================
    for idx, abbr in enumerate(metapath_labels):
        ax_attn.plot(
            epochs,
            epoch_attn_weights[:, idx],
            label=abbr
        )

    ax_attn.axvline(best_epoch, ls="--", lw=1, color="k", alpha=0.6)
    ax_attn.set_xlabel("Epoch")
    ax_attn.set_ylabel("Attention weight")
    ax_attn.set_title("Attention Weight Evolution")
    ax_attn.grid(alpha=0.3)

    # ==================================================
    # Train / validation F1 curves
    # ==================================================
    train_macro_hist = np.asarray(train_macro_hist)
    val_macro_hist = np.asarray(val_macro_hist)

    ax_f1.plot(epochs, train_macro_hist, label="Train Macro-F1")
    ax_f1.plot(epochs, val_macro_hist, label="Val Macro-F1")

    ax_f1.axvline(best_epoch, ls="--", lw=1, color="k", alpha=0.6)

    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("Macro-F1")
    ax_f1.set_title("Train / Val Macro-F1 Evolution")
    ax_f1.legend(frameon=False, fontsize=9)
    ax_f1.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

def _append_row_to_csv(csv_path: str, row_dict: dict):
    """
    Append one row to a CSV file.

    If the file does not exist:
        - create it
        - write header

    If new columns appear:
        - rewrite file with merged header
    """

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    if not os.path.exists(csv_path):

        headers = list(row_dict.keys())

        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerow(row_dict)

        return headers

    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        existing_rows = list(reader)
        existing_headers = reader.fieldnames or []

    new_headers = list(row_dict.keys())
    combined_headers = existing_headers[:]

    for h in new_headers:
        if h not in combined_headers:
            combined_headers.append(h)

    if combined_headers != existing_headers:

        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=combined_headers
            )

            writer.writeheader()

            for row in existing_rows:
                writer.writerow(
                    {h: row.get(h, "") for h in combined_headers}
                )

            writer.writerow(
                {h: row_dict.get(h, "") for h in combined_headers}
            )

    else:
        with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=combined_headers
            )

            writer.writerow(
                {h: row_dict.get(h, "") for h in combined_headers}
            )

    return combined_headers

def write_results_row_to_csv(
    result_row: dict,
    dataset_title: str,
    results_dir: str = "results",
):
    """
    Write one result row to a local CSV file.

    Example:
        results/DBLP-results.csv
    """

    safe_title = dataset_title.replace("/", "_").replace(" ", "_")

    csv_path = os.path.join(
        results_dir,
        f"{safe_title}.csv"
    )

    headers = _append_row_to_csv(csv_path, result_row)

    return {
        "csv_path": csv_path,
        "headers": headers
    }

def hg_propagate_feat_dgl(
    g,
    tgt_type,
    num_hops,
    max_length,
    extra_metapath,
    verbose=True
):
    """
    Propagate node features hop by hop in a DGL heterogeneous graph.
    """

    for hop in range(1, max_length):

        # Metapaths to preserve
        reserve_heads = [
            ele[:hop]
            for ele in extra_metapath
            if len(ele) > hop
        ]

        # Iterate over edge types
        for etype in g.etypes:

            stype, _, dtype = g.to_canonical_etype(etype)

            for k in list(g.nodes[stype].data.keys()):

                # Propagate only current hop length
                if len(k) == hop:

                    current_dst_name = f'{dtype}{k}'

                    if (
                        (hop == num_hops and dtype != tgt_type and k not in reserve_heads)
                        or
                        (hop > num_hops and k not in reserve_heads)
                    ):
                        continue

                    # Message passing
                    g[etype].update_all(
                        fn.copy_u(k, 'message'),
                        fn.mean('message', current_dst_name),
                        etype=etype
                    )

        # Remove temporary features from non-target node types
        for ntype in g.ntypes:

            if ntype == tgt_type:
                continue

            removes = []

            for k in g.nodes[ntype].data.keys():
                if len(k) <= hop:
                    removes.append(k)

            for k in removes:
                g.nodes[ntype].data.pop(k)

        gc.collect()

        if verbose:
            for ntype in g.ntypes:
                for k, v in g.nodes[ntype].data.items():
                    print(
                        f'{ntype} {k} {v.shape}',
                        v[:, -1].max(),
                        v[:, -1].mean()
                    )

    return g

def select_topk_diverse_metapaths(
    starting_metapaths,
    mean_weights,
    node_types,
    top_k
):
    """
    Select top-k metapaths while encouraging type diversity.

    Parameters
    ----------
    starting_metapaths : list[str]

    mean_weights : np.ndarray

    node_types : list[str]
        Example: ['M', 'A', 'D', 'K']

    top_k : int
    """

    starting_metapaths = list(starting_metapaths)
    mean_weights = np.asarray(mean_weights)

    # Types present in each metapath
    mp_types = [
        set(ch for ch in mp if ch in node_types)
        for mp in starting_metapaths
    ]

    # Sort by descending importance
    sorted_idx = np.argsort(mean_weights)[::-1]

    selected_idx = []
    covered = set()

    # ==================================================
    # Phase 1: maximize coverage
    # ==================================================
    for idx in sorted_idx:

        if len(selected_idx) >= min(top_k, len(node_types)):
            break

        types_here = mp_types[idx]
        new_types = types_here - covered

        if len(new_types) > 0:
            selected_idx.append(idx)
            covered |= types_here

    # ==================================================
    # Phase 2: complete with strongest remaining paths
    # ==================================================
    for idx in sorted_idx:

        if len(selected_idx) == top_k:
            break

        if idx in selected_idx:
            continue

        selected_idx.append(idx)

    return [
        starting_metapaths[i]
        for i in selected_idx
    ]