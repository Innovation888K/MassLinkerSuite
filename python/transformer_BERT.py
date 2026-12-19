"""
BERT-style Transformer classifier for MassLinker metabolic tokens.

This module keeps the encoder architecture of `transformer.py` and adds a
BERT-style representation-learning stage before classification. The training
procedure has two stages:

Stage A, masked-token pretraining. A random 15% of the metabolic tokens of each
sample are replaced by a learnable mask token, and the encoder is trained to
rebuild the standardized raw token features of the masked positions. A
supervised-contrastive term on the pooled embedding keeps same-class samples
close, which prevents the collapse that a pure reconstruction objective can
produce. Only the training partition is used in this stage.

Stage B, classification. The classification head is trained separately: first
as a linear probe on the frozen encoder, then as a full fine-tune of encoder
and head together. The best model is selected according to validation accuracy,
so the test partition never takes part in model selection.

The weighted focal loss of `transformer.py` is reused for the classification
stage, so both scripts handle class imbalance in the same way.
"""

from data import ExcelDataset
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim
from tqdm import tqdm
import numpy as np
import logging
from datetime import datetime

from transformer import transformer_encoder, WeightedFocalLoss, get_class_weights


class SupConLoss(nn.Module):
    """
    Supervised contrastive loss on normalized embeddings.

    Samples of the same class are pulled together and samples of different
    classes are pushed apart, which keeps the pretrained embedding space
    discriminative instead of only reconstructive.

    Parameters
    ----------
    temperature : float, optional
        Temperature of the similarity scaling.
    """

    def __init__(self, temperature=0.1):
        """
        Initialize the supervised contrastive loss.
        """
        super().__init__()
        self.T = temperature

    def forward(self, feats, labels):
        """
        Compute the supervised contrastive loss of one batch.

        Parameters
        ----------
        feats : torch.Tensor
            Embeddings with shape batch_size x feature_dim.
        labels : torch.Tensor
            Class labels of the batch.

        Returns
        -------
        torch.Tensor
            Contrastive loss value.
        """
        feats = F.normalize(feats, dim=1)
        sim = feats @ feats.t() / self.T

        # A sample is never compared with itself.
        eye = torch.eye(len(feats), dtype=torch.bool, device=feats.device)
        sim = sim.masked_fill(eye, float("-inf"))
        logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)

        # Positive pairs are the samples that share the label of the anchor.
        pos = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~eye
        if pos.sum() == 0:
            return feats.new_tensor(0.0)

        return -(logp.masked_fill(~pos, 0.0)).sum() / pos.sum()


class transformer_BERT_language(nn.Module):
    """
    Transformer classifier with a BERT-style masked-token pretraining head.

    Each MassLinker sample is treated as a sequence of metabolic tokens. The
    token features are projected into an embedding space, processed by
    Transformer encoder blocks and used by two heads: a reconstruction head
    that rebuilds masked token features during pretraining, and a
    classification head that is trained afterwards.

    Parameters
    ----------
    in_chans : int, optional
        Number of input features per token. For MassLinker, the default is 60,
        corresponding to 3 RBF parameter types and 20 RBF components.
    embed_dim : int, optional
        Token embedding dimension.
    depth : int, optional
        Number of Transformer encoder blocks.
    n_heads : int, optional
        Number of self-attention heads.
    seq_len : int, optional
        Number of MassLinker metabolic tokens in each sample.
    class_count : int, optional
        Number of output classes.
    """

    def __init__(self, in_chans=60, embed_dim=512, depth=12, n_heads=16,
                 seq_len=5194, class_count=2):
        """
        Initialize the BERT-style Transformer model.
        """
        super().__init__()

        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.seq_len = seq_len
        self.depth = depth
        self.n_heads = n_heads

        # Project RBF-derived token features into the Transformer embedding space.
        self.linear = nn.Linear(in_chans, embed_dim)

        # Learnable token that replaces the masked positions during pretraining.
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.normal_(self.mask_token, std=.02)

        self.transformer = transformer_encoder(embed_dim=embed_dim, n_heads=n_heads, num_layers=depth)
        self.layer_norm = nn.LayerNorm(embed_dim)

        # Reconstruction head of the pretraining stage.
        self.rebuild = nn.Linear(embed_dim, in_chans)

        # Classification head, trained in the second stage.
        self.flattener = nn.Flatten()
        self.fc0 = nn.Linear(embed_dim * seq_len, int(embed_dim / 2))
        self.fc1 = nn.Linear(int(embed_dim / 2), class_count)

        # Apply truncated normal initialization to supported layers.
        self.apply(self._init_weights)

    def _init_weights(self, m):
        """
        Initialize model weights using truncated normal initialization.

        Parameters
        ----------
        m : torch.nn.Module
            Module to initialize.
        """
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)
            nn.init.constant_(m.bias, 0)

    def embed(self, x, mask=None):
        """
        Project tokens and optionally replace masked positions.

        Parameters
        ----------
        x : torch.Tensor
            Input MassLinker token tensor with shape
            batch_size x seq_len x in_chans.
        mask : torch.Tensor, optional
            Boolean tensor with shape batch_size x seq_len marking the tokens
            that are replaced by the mask token.

        Returns
        -------
        torch.Tensor
            Token embeddings with shape batch_size x seq_len x embed_dim.
        """
        x = self.layer_norm(self.linear(x))

        # Masked positions are replaced in the embedding space, as in BERT.
        if mask is not None:
            mask_token = self.mask_token.expand(x.shape[0], x.shape[1], -1)
            x = torch.where(mask.unsqueeze(-1), mask_token, x)

        return x

    def encode(self, x, mask=None):
        """
        Contextualize tokens with the Transformer encoder.

        Parameters
        ----------
        x : torch.Tensor
            Input MassLinker token tensor.
        mask : torch.Tensor, optional
            Boolean tensor marking the masked tokens.

        Returns
        -------
        torch.Tensor
            Contextualized token embeddings.
        """
        return self.transformer(F.gelu(self.embed(x, mask)))

    def rebuild_tokens(self, x, mask):
        """
        Reconstruct the raw token features of the masked positions.

        Parameters
        ----------
        x : torch.Tensor
            Input MassLinker token tensor.
        mask : torch.Tensor
            Boolean tensor marking the masked tokens.

        Returns
        -------
        torch.Tensor
            Reconstructed token features with shape
            batch_size x seq_len x in_chans.
        """
        return self.rebuild(self.encode(x, mask))

    def forward(self, x, mask=None):
        """
        Forward pass of the classification head.

        Parameters
        ----------
        x : torch.Tensor
            Input MassLinker token tensor with shape approximately
            batch_size x seq_len x in_chans.
        mask : torch.Tensor, optional
            Boolean tensor marking masked tokens. Classification uses the
            unmasked tokens, so this is normally left as None.

        Returns
        -------
        torch.Tensor
            Raw class logits.
        """
        # Contextualize MassLinker tokens using Transformer self-attention.
        x = self.encode(x, mask)

        # Flatten token embeddings and apply classification layers.
        x = F.gelu(self.flattener(x))
        x = F.gelu(self.fc0(x))
        x = self.fc1(x)

        return x


if __name__ == "__main__":
    """
    Pretrain and fine-tune the BERT-style Transformer classifier.

    Original samples are split into training, validation and test partitions at
    a 6:2:2 ratio, and augmented samples are added to the training partition
    only. Stage A pretrains the encoder on the training partition, Stage B
    trains the classification head first with the encoder frozen and then
    fine-tunes both. The best model of each classification stage is selected
    according to validation accuracy.
    """
    log_filename = f"training_log_BERT_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )

    logger = logging.getLogger(__name__)

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    # Load the full MassLinker dataset containing original samples.
    dataset = joblib.load(r"merged_dataset_enhanced_total.joblib")

    # Initialize the BERT-style Transformer classifier.
    model = transformer_BERT_language(class_count=len(set(dataset.classes)), embed_dim=512, n_heads=8,
                                      depth=8).to(device)

    # Convert MassLinker token tensors into sequence format:
    # sample_count x token_count x 60 RBF-derived features.
    x = dataset.samples
    x = torch.reshape(x, (x.shape[0], x.shape[1], 60))

    y = dataset.is_positive
    y = torch.tensor(y, dtype=torch.long)

    # Split original samples into training, validation and test partitions at a
    # 6:2:2 ratio. Model selection uses the validation partition only.
    train_idx, holdout_idx = train_test_split(
        [i for i in range(len(x))], test_size=0.4, random_state=42, stratify=y
    )
    val_idx, test_idx = train_test_split(
        holdout_idx, test_size=0.5, random_state=42, stratify=y[holdout_idx].numpy()
    )

    x_val = x[[i for i in val_idx]]
    y_val = torch.tensor(y[[i for i in val_idx]], dtype=torch.long)

    x_test = x[[i for i in test_idx]]
    y_test = torch.tensor(y[[i for i in test_idx]], dtype=torch.long)

    # Load the augmented MassLinker dataset and use augmented samples only for
    # training, avoiding augmentation leakage into validation and test sets.
    enhanced_dataset = joblib.load(r"merged_dataset_enhanced.joblib")

    train_enhanced_idx = []
    train_x_name = [dataset.name[i] for i in train_idx]

    for i in range(len(enhanced_dataset)):
        if enhanced_dataset.name[i] in train_x_name:
            train_enhanced_idx.append(i)

    x_enhanced = enhanced_dataset.samples
    x_enhanced = torch.reshape(x_enhanced, (x_enhanced.shape[0], x_enhanced.shape[1], 60))

    y_enhanced = enhanced_dataset.is_positive
    y_enhanced = torch.tensor(y_enhanced, dtype=torch.long)

    x_train = x_enhanced[[i for i in train_enhanced_idx]]
    y_train = y_enhanced[[i for i in train_enhanced_idx]]

    # Standardize the token features with training statistics only, so that the
    # reconstruction target of Stage A is on a comparable scale.
    train_mean = x_train.mean(dim=(0, 1), keepdim=True)
    train_std = x_train.std(dim=(0, 1), keepdim=True)
    train_std = torch.where(train_std > 0, train_std, torch.ones_like(train_std))

    x_train_std = (x_train - train_mean) / train_std
    x_val_std = (x_val - train_mean) / train_std
    x_test_std = (x_test - train_mean) / train_std

    # Compute class weights for weighted focal loss.
    class_weights = get_class_weights(y_train).to(device)
    criterion = WeightedFocalLoss(alpha=class_weights, gamma=2)

    batch_size = 16
    mask_frac = 0.15
    sup_weight = 0.5

    train_dataset = TensorDataset(x_train_std, y_train)
    val_dataset = TensorDataset(x_val_std, y_val)
    test_dataset = TensorDataset(x_test_std, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # ---------------------------------------------------------------- Stage A
    # Masked-token pretraining on the training partition only.
    pretrain_epochs = 150
    supcon = SupConLoss(temperature=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01)

    for epoch in tqdm(range(pretrain_epochs)):
        model.train()

        reconstruction_loss = 0.0
        contrastive_loss = 0.0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()

            # Mask a random subset of the tokens of every sample.
            mask = torch.rand(batch_x.shape[0], batch_x.shape[1], device=device) < mask_frac
            if not mask.any():
                continue

            hidden = model.encode(batch_x, mask)
            rebuilt = model.rebuild(hidden)

            # The reconstruction loss is computed on the masked positions only.
            loss_reconstruction = F.mse_loss(rebuilt[mask], batch_x[mask])

            # The contrastive term uses the pooled embedding of the same batch.
            pooled = hidden.mean(dim=1)
            loss_contrastive = supcon(pooled, batch_y)

            loss = loss_reconstruction + sup_weight * loss_contrastive

            loss.backward()
            optimizer.step()

            reconstruction_loss += loss_reconstruction.item()
            contrastive_loss += loss_contrastive.item()

        logger.info(f'Pretrain epoch [{epoch + 1}/{pretrain_epochs}]')
        logger.info(f'Reconstruction loss: {reconstruction_loss / len(train_loader):.4f}, '
                    f'Contrastive loss: {contrastive_loss / len(train_loader):.4f}')
        logger.info('-' * 60)

    # ---------------------------------------------------------------- Stage B
    # The classification head is trained first with the encoder frozen, then
    # the whole model is fine-tuned. Both stages select by validation accuracy.
    def evaluate(loader):
        """
        Return the accuracy of the classification head on one partition.
        """
        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():
            for batch_x, batch_y in loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)

                outputs = model(batch_x)

                _, predicted = torch.max(outputs.data, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()

        return 100 * correct / total

    head_parameters = list(model.fc0.parameters()) + list(model.fc1.parameters())
    encoder_parameters = [p for n, p in model.named_parameters()
                          if not n.startswith("fc0") and not n.startswith("fc1")]

    # Stage B1, linear probe: the encoder stays frozen.
    for parameter in encoder_parameters:
        parameter.requires_grad = False

    probe_epochs = 50
    best_accuracy = 0
    optimizer = optim.AdamW(head_parameters, lr=0.001)

    for epoch in tqdm(range(probe_epochs)):
        model.train()

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()

            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)

            loss.backward()
            optimizer.step()

        val_accuracy = evaluate(val_loader)

        logger.info(f'Probe epoch [{epoch + 1}/{probe_epochs}], Validation accuracy: {val_accuracy:.2f}%')

        # Keep the checkpoint with the highest validation accuracy.
        if val_accuracy >= best_accuracy:
            best_accuracy = val_accuracy
            torch.save(model.state_dict(), 'best_model_BERT.pth')
            logger.info(f'Best model saved. Validation accuracy: {best_accuracy:.2f}%')

    # Stage B2, full fine-tune: the encoder is trained together with the head.
    for parameter in encoder_parameters:
        parameter.requires_grad = True

    finetune_epochs = 60
    best_accuracy = 0
    optimizer = optim.AdamW([{'params': encoder_parameters, 'lr': 0.0001},
                             {'params': head_parameters, 'lr': 0.001}])

    for epoch in tqdm(range(finetune_epochs)):
        model.train()

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()

            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)

            loss.backward()
            optimizer.step()

        val_accuracy = evaluate(val_loader)

        logger.info(f'Fine-tune epoch [{epoch + 1}/{finetune_epochs}], Validation accuracy: {val_accuracy:.2f}%')

        # Keep the checkpoint with the highest validation accuracy.
        if val_accuracy >= best_accuracy:
            best_accuracy = val_accuracy
            torch.save(model.state_dict(), 'best_model_BERT.pth')
            logger.info(f'Best model saved. Validation accuracy: {best_accuracy:.2f}%')

    logger.info(f"Training completed. Best validation accuracy: {best_accuracy:.2f}%")

    torch.save(model.state_dict(), 'final_model_BERT.pth')

    # Report the test partition once, using the validation-selected checkpoint.
    model.load_state_dict(torch.load('best_model_BERT.pth', map_location=device))

    test_accuracy = evaluate(test_loader)

    logger.info(f"Test accuracy of the best validation model: {test_accuracy:.2f}%")
