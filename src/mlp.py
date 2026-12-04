"""PyTorch MLP wrapped as a scikit-learn classifier, so it plugs into build_pipeline, cv_scores and evaluate unchanged.

The training part received by `fit` is split again into an inner training set and an inner validation set. The inner
validation set is used for monitoring and early stopping only, so the outer validation fold is never seen in training.
"""
import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    """Fully connected network for binary classification, trained with BCEWithLogitsLoss and Adam.

    Parameters are stored as given (scikit-learn convention), so `clone` and `get_params` work.
    pos_weight: None (no weighting), "auto" (n_neg / n_pos of the inner training set) or a float.
    sampler: "none" (shuffled batches) or "weighted" (batches resampled so both classes are equally likely).
    """

    def __init__(self, hidden_sizes=(64, 32), dropout=0.0, batch_norm=False, lr=1e-3, weight_decay=0.0,
                 batch_size=256, max_epochs=100, early_stopping=False, patience=10, pos_weight=None,
                 sampler="none", val_fraction=0.15, random_state=42):
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.batch_norm = batch_norm
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.early_stopping = early_stopping
        self.patience = patience
        self.pos_weight = pos_weight
        self.sampler = sampler
        self.val_fraction = val_fraction
        self.random_state = random_state

    def _build_network(self, n_features):
        """Linear -> [BatchNorm] -> ReLU -> [Dropout] for each hidden layer, then one output logit."""
        layers, width = [], n_features
        for size in self.hidden_sizes:
            layers.append(nn.Linear(width, size))
            if self.batch_norm:
                layers.append(nn.BatchNorm1d(size))
            layers.append(nn.ReLU())
            if self.dropout > 0:
                layers.append(nn.Dropout(self.dropout))
            width = size
        layers.append(nn.Linear(width, 1))
        return nn.Sequential(*layers)

    def _check_params(self):
        if self.sampler not in ("none", "weighted"):
            raise ValueError("sampler must be 'none' or 'weighted'")
        if not (self.pos_weight is None or self.pos_weight == "auto" or isinstance(self.pos_weight, (int, float))):
            raise ValueError("pos_weight must be None, 'auto' or a number")
        if not 0 < self.val_fraction < 1:
            raise ValueError("val_fraction must be in (0, 1): the inner validation set is needed for monitoring")

    def _logits(self, X):
        self.model_.eval()
        with torch.no_grad():
            return self.model_(torch.as_tensor(X, dtype=torch.float32)).squeeze(1)

    def fit(self, X, y):
        """Train on X, y (already preprocessed). Fills history_, best_epoch_, n_epochs_ and val_proba_history_.

        best_epoch_ is the epoch with the highest inner validation AP. Its weights are restored only when
        early_stopping=True; otherwise the model keeps the weights of the last epoch.
        """
        self._check_params()
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("TorchMLPClassifier is a binary classifier")
        y = (y == self.classes_[1]).astype(np.float32)
        self.n_features_in_ = X.shape[1]

        # Inner split of the training part only (stratified: about 6% frauds on both sides).
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=self.val_fraction, stratify=y, random_state=self.random_state)
        n_pos = float(y_tr.sum())
        n_neg = float(len(y_tr) - n_pos)
        if self.pos_weight == "auto":
            self.pos_weight_ = n_neg / n_pos  # computed on this inner training set, never on the whole file
        else:
            self.pos_weight_ = None if self.pos_weight is None else float(self.pos_weight)

        # fork_rng: the seed below fixes weight init, dropout and batch order without touching the caller's RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.random_state)
            generator = torch.Generator().manual_seed(self.random_state)
            self._train(X_tr, y_tr, X_val, y_val, generator)
        return self

    def _train(self, X_tr, y_tr, X_val, y_val, generator):
        X_tr_t, y_tr_t = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
        dataset = TensorDataset(X_tr_t, y_tr_t)
        drop_last = self.batch_norm  # a batch of one sample would break BatchNorm in training mode
        if self.sampler == "weighted":
            class_count = np.bincount(y_tr.astype(int))
            sample_weight = torch.as_tensor(1.0 / class_count[y_tr.astype(int)], dtype=torch.double)
            sampler = WeightedRandomSampler(sample_weight, num_samples=len(y_tr), replacement=True, generator=generator)
            loader = DataLoader(dataset, batch_size=self.batch_size, sampler=sampler, drop_last=drop_last)
        else:
            loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=generator,
                                drop_last=drop_last)

        self.model_ = self._build_network(X_tr.shape[1])
        weight = None if self.pos_weight_ is None else torch.tensor(self.pos_weight_)
        criterion = nn.BCEWithLogitsLoss(pos_weight=weight)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        linears = [m for m in self.model_ if isinstance(m, nn.Linear)]
        linear = list(zip([f"hidden{i}" for i in range(1, len(linears))] + ["output"], linears))

        self.history_ = {"epoch": [], "batch_loss": [], "train_loss": [], "val_loss": [], "val_logloss": [],
                         "train_ap": [], "val_ap": [], "lr": []}
        unweighted = nn.BCEWithLogitsLoss()  # plain log loss: comparable across weighting schemes
        self.history_.update({f"grad_norm_{name}": [] for name, _ in linear})
        self.val_y_ = y_val.astype(int)
        val_proba = [torch.sigmoid(self._logits(X_val)).numpy()]  # epoch 0: before any update
        X_val_t, y_val_t = torch.from_numpy(X_val), torch.from_numpy(y_val)

        best_ap, best_state, self.best_epoch_, waited = -np.inf, None, 0, 0
        for epoch in range(1, self.max_epochs + 1):
            self.model_.train()
            batch_losses, grad_sums = [], {name: 0.0 for name, _ in linear}
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(self.model_(xb).squeeze(1), yb)
                loss.backward()
                for name, layer in linear:
                    grad_sums[name] += layer.weight.grad.norm().item()
                optimizer.step()
                batch_losses.append(loss.item())

            # Both losses in evaluation mode (no dropout, BatchNorm running stats), with the training criterion.
            train_logits, val_logits = self._logits(X_tr), self._logits(X_val)
            h = self.history_
            h["epoch"].append(epoch)
            h["batch_loss"].append(float(np.mean(batch_losses)))
            h["train_loss"].append(criterion(train_logits, y_tr_t).item())
            h["val_loss"].append(criterion(val_logits, y_val_t).item())
            h["val_logloss"].append(unweighted(val_logits, y_val_t).item())
            h["train_ap"].append(average_precision_score(y_tr, train_logits.numpy()))
            h["val_ap"].append(average_precision_score(y_val, val_logits.numpy()))
            h["lr"].append(optimizer.param_groups[0]["lr"])
            for name, _ in linear:
                h[f"grad_norm_{name}"].append(grad_sums[name] / len(batch_losses))
            val_proba.append(torch.sigmoid(val_logits).numpy())

            if h["val_ap"][-1] > best_ap:
                best_ap, self.best_epoch_, waited = h["val_ap"][-1], epoch, 0
                best_state = {k: v.detach().clone() for k, v in self.model_.state_dict().items()}
            else:
                waited += 1
            if self.early_stopping and waited >= self.patience:
                break

        self.n_epochs_ = len(self.history_["epoch"])
        self.val_proba_history_ = np.vstack(val_proba)  # row e = inner validation probabilities after epoch e
        if self.early_stopping:
            self.model_.load_state_dict(best_state)  # restore the weights of the best inner validation AP
        self.model_.eval()

    def decision_function(self, X):
        """Logits (log-odds of fraud), one value per row."""
        check_is_fitted(self, "model_")
        return self._logits(np.asarray(X, dtype=np.float32)).numpy()

    def predict_proba(self, X):
        """Probabilities of the two classes, columns ordered as classes_."""
        p = 1.0 / (1.0 + np.exp(-self.decision_function(X).astype(np.float64)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        """Class with probability at least 0.5. The decision threshold is set later, from the costs."""
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]
