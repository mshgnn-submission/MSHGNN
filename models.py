import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_sparse import SparseTensor

class MSHGNN(nn.Module):
    def __init__(self, data_size, hidden_dim, num_classes, dropout, n_fp_layers, is_multilabel):
        """
        Parameters
        ----------
        data_size : dict
            Dictionary mapping each metapath to its input dimension.
            Example:
                {'MDM': 3489, 'MAM': 3489, 'MKM': 128}

        hidden_dim : int
            Shared latent embedding dimension.

        num_classes : int
            Number of output classes.

        dropout : float
            Dropout rate.

        n_fp_layers : int
            Number of feature projection layers.

        is_multilabel : bool
            Whether the task is multi-label classification.
        """
        super().__init__()

        self.feat_keys = list(data_size.keys())
        self.num_metapaths = len(self.feat_keys)
        self.hidden_dim = hidden_dim
        self.is_multilabel = is_multilabel

        # ==================================================
        # One projection MLP per metapath
        # Each metapath is projected into a shared latent space
        # ==================================================
        self.proj_per_meta = nn.ModuleDict()

        for key, input_dim in data_size.items():

            layers = [
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.PReLU(),
                nn.Dropout(dropout),
            ]

            for _ in range(n_fp_layers - 1):
                layers.extend([
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.PReLU(),
                    nn.Dropout(dropout),
                ])

            self.proj_per_meta[key] = nn.Sequential(*layers)

        # ==================================================
        # Global attention: one learnable scalar per metapath
        # ==================================================
        self.attention_weights = nn.Parameter(
            torch.zeros(self.num_metapaths)
        )

        # ==================================================
        # Final classifier
        # ==================================================
        self.classifier = nn.Sequential(
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, raw_feats, batch_idx=None):
        """
        Parameters
        ----------
        raw_feats : dict
            Dictionary:
                metapath -> Tensor[num_nodes, input_dim]

        batch_idx : Tensor or None
            Optional node indices for mini-batch training.

        Returns
        -------
        logits : Tensor
            Shape: [batch_size, num_classes]
        """

        # --------------------------------------------------
        # Select batch or use full graph
        # --------------------------------------------------
        if batch_idx is None:
            feats = raw_feats
        else:
            feats = {
                k: v[batch_idx]
                for k, v in raw_feats.items()
            }

        # --------------------------------------------------
        # Step 1: project each metapath separately
        # --------------------------------------------------
        meta_embs = []

        for key in self.feat_keys:
            x_k = feats[key]                          # [B, d_k]
            h_k = self.proj_per_meta[key](x_k)       # [B, H]
            meta_embs.append(h_k)

        # --------------------------------------------------
        # Step 2: stack metapath embeddings
        # Shape: [P, B, H]
        # --------------------------------------------------
        stacked = torch.stack(meta_embs, dim=0)

        # --------------------------------------------------
        # Step 3: global metapath attention
        # --------------------------------------------------
        alpha = F.softmax(self.attention_weights, dim=0)   # [P]
        alpha = alpha.view(-1, 1, 1)                       # [P,1,1]

        fused = (stacked * alpha).sum(dim=0)               # [B,H]

        # --------------------------------------------------
        # Step 4: classification
        # --------------------------------------------------
        logits = self.classifier(fused)

        return logits

class MSHGNN_SPARSE(nn.Module):
    """
    Sparse version of MSHGNN.

    raw_feats[k] must be SparseTensor.

    Useful for very high-dimensional sparse metapath features
    (e.g. Freebase with feature type = 2).
    """

    def __init__(self, data_size, hidden_dim, num_classes, dropout, n_fp_layers, is_multilabel):
        super().__init__()

        self.feat_keys = list(data_size.keys())
        self.num_metapaths = len(self.feat_keys)
        self.hidden_dim = hidden_dim
        self.is_multilabel = is_multilabel
        self.n_fp_layers = n_fp_layers

        # ==================================================
        # Sparse first projection:
        # SparseTensor @ dense weight matrix
        # ==================================================
        self.W0 = nn.ParameterDict()
        self.post = nn.ModuleDict()

        for key, input_dim in data_size.items():

            self.W0[key] = nn.Parameter(
                torch.empty(input_dim, hidden_dim)
            )

            nn.init.xavier_uniform_(self.W0[key])

            layers = []

            for _ in range(n_fp_layers - 1):
                layers.extend([
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.PReLU(),
                    nn.Dropout(dropout),
                ])

            self.post[key] = (
                nn.Sequential(*layers)
                if layers else nn.Identity()
            )

        self.norm0 = nn.ModuleDict({
            k: nn.LayerNorm(hidden_dim)
            for k in self.feat_keys
        })

        self.act0 = nn.ModuleDict({
            k: nn.PReLU()
            for k in self.feat_keys
        })

        self.drop0 = nn.ModuleDict({
            k: nn.Dropout(dropout)
            for k in self.feat_keys
        })

        # ==================================================
        # Global attention
        # ==================================================
        self.attention_weights = nn.Parameter(
            torch.zeros(self.num_metapaths)
        )

        # ==================================================
        # Final classifier
        # ==================================================
        self.classifier = nn.Sequential(
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, raw_feats, batch_idx=None):

        meta_embs = []

        for key in self.feat_keys:

            x_k = raw_feats[key]

            if batch_idx is not None:
                x_k = x_k[batch_idx]

            if not isinstance(x_k, SparseTensor):
                raise TypeError(
                    f"MSHGNN_SPARSE expects SparseTensor, "
                    f"but raw_feats['{key}'] is {type(x_k)}"
                )

            # ----------------------------------------------
            # Sparse × Dense -> Dense
            # ----------------------------------------------
            h_k = x_k.matmul(self.W0[key])

            h_k = self.norm0[key](h_k)
            h_k = self.act0[key](h_k)
            h_k = self.drop0[key](h_k)

            h_k = self.post[key](h_k)

            meta_embs.append(h_k)

        # ----------------------------------------------
        # Stack embeddings
        # ----------------------------------------------
        stacked = torch.stack(meta_embs, dim=0)   # [P,B,H]

        # ----------------------------------------------
        # Global attention fusion
        # ----------------------------------------------
        alpha = F.softmax(
            self.attention_weights,
            dim=0
        ).view(-1, 1, 1)

        fused = (stacked * alpha).sum(dim=0)

        # ----------------------------------------------
        # Classification
        # ----------------------------------------------
        logits = self.classifier(fused)

        return logits