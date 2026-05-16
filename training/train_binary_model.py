"""
train_binary_model.py
======================
Binary Cataract Detection — Cataract vs Normal

Architecture:
  1. Multi-Scale Feature Extraction  — parallel 3x3, 5x5, 7x7 convolutions
  2. MobileNetV3Large Backbone       — lightweight, pretrained on ImageNet
  3. Swin Transformer Block          — global attention across lens region
  4. Classical CV Stream             — SIFT + GLCM features (132-dim vector)
  5. GAIN Fusion                     — Guided Attention Inference Network
  6. Global Average Pooling + FC     — final binary classifier

Output:
  models/binary_model.keras
  models/binary_model_info.json
  models/cv_scaler.pkl

Run from project root:
  python training/train_binary_model.py
"""

import os
import sys
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import cv2
import joblib

# ── project root on path so utils/ imports work ──────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.roi_extraction        import extract_roi
from training.feature_extraction import extract_features

import tensorflow as tf
from tensorflow                 import keras
from keras                      import layers, Model, Input
from keras.applications         import MobileNetV3Large
from keras.optimizers           import Adam
from keras.callbacks            import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)
from sklearn.model_selection    import train_test_split
from sklearn.preprocessing      import StandardScaler
from sklearn.metrics            import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)

print(f"TensorFlow  : {tf.__version__}")
print(f"Keras       : {keras.__version__}")
print(f"GPU devices : {tf.config.list_physical_devices('GPU')}")


# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────────────────────

IMG_SIZE            = 224
BATCH_SIZE          = 16
EPOCHS              = 50
LEARNING_RATE       = 1e-4
DROPOUT_RATE        = 0.4

# Lower than 0.5 → catches more cataracts → fewer false negatives
INFERENCE_THRESHOLD = 0.35

DATASET_PATH        = os.path.join(ROOT, "dataset")
MODELS_DIR          = os.path.join(ROOT, "models")
CLASSES             = ["normal", "cataract"]   # 0 = normal, 1 = cataract
SIFT_GLCM_DIM       = 132                      # 128 SIFT + 4 GLCM


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 1 — LOAD DATASET
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset():
    """
    Loads all images from dataset/normal and dataset/cataract.
    For each image:
      - extract_roi()      crops lens region via Hough circles
      - extract_features() gets SIFT + GLCM 132-dim vector
    Returns:
      images   : float32 (N, 224, 224, 3) normalised 0-1
      cv_feats : float32 (N, 132)
      labels   : float32 (N,)  0=normal 1=cataract
    """
    images   = []
    cv_feats = []
    labels   = []

    print("\n[1/5] Loading dataset...")

    for label_idx, class_name in enumerate(CLASSES):
        folder = os.path.join(DATASET_PATH, class_name)

        if not os.path.exists(folder):
            print(f"  WARNING: {folder} not found — skipping")
            continue

        files = sorted([
            f for f in os.listdir(folder)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ])
        print(f"  {class_name:10s} : {len(files)} images")

        for fname in files:
            img = cv2.imread(os.path.join(folder, fname))
            if img is None:
                continue

            # lens ROI crop — your existing util
            img  = extract_roi(img)
            img  = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

            # SIFT + GLCM — your existing util
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            feat = extract_features(gray)              # (132,)

            # BGR → RGB for Keras
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            images.append(img_rgb)
            cv_feats.append(feat)
            labels.append(label_idx)

    images   = np.array(images,   dtype=np.float32) / 255.0
    cv_feats = np.array(cv_feats, dtype=np.float32)
    labels   = np.array(labels,   dtype=np.float32)

    print(f"\n  Total    : {len(labels)}")
    print(f"  Normal   : {int(np.sum(labels == 0))}")
    print(f"  Cataract : {int(np.sum(labels == 1))}")

    return images, cv_feats, labels


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 2 — MULTI-SCALE FEATURE EXTRACTION BLOCK
# ─────────────────────────────────────────────────────────────────────────────

def multi_scale_block(x):
    """
    3 parallel convolutions → concatenate.
    3x3 catches fine edges, 5x5 mid texture, 7x7 broad opacity.
    """
    b3 = layers.Conv2D(32, (3,3), padding="same", use_bias=False)(x)
    b3 = layers.BatchNormalization()(b3)
    b3 = layers.ReLU()(b3)

    b5 = layers.Conv2D(32, (5,5), padding="same", use_bias=False)(x)
    b5 = layers.BatchNormalization()(b5)
    b5 = layers.ReLU()(b5)

    b7 = layers.Conv2D(32, (7,7), padding="same", use_bias=False)(x)
    b7 = layers.BatchNormalization()(b7)
    b7 = layers.ReLU()(b7)

    return layers.Concatenate()([b3, b5, b7])   # (224, 224, 96)


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 3 — SWIN TRANSFORMER BLOCK
# ─────────────────────────────────────────────────────────────────────────────

def swin_block(x, num_heads=4):
    """
    Pure Keras Swin-inspired block.
    Captures long-range dependencies across the lens —
    something local convolutions alone cannot do.
    """
    _, H, W, C = x.shape

    # norm → flatten → MHSA → residual
    xn   = layers.LayerNormalization(epsilon=1e-6)(x)
    xseq = layers.Reshape((H * W, C))(xn)
    attn = layers.MultiHeadAttention(
        num_heads = num_heads,
        key_dim   = max(C // num_heads, 1),
        dropout   = 0.1
    )(xseq, xseq)
    xseq = layers.Add()([xseq, attn])

    # MLP → residual
    xm   = layers.LayerNormalization(epsilon=1e-6)(xseq)
    xm   = layers.Dense(C * 4, activation="gelu")(xm)
    xm   = layers.Dropout(0.1)(xm)
    xm   = layers.Dense(C)(xm)
    xseq = layers.Add()([xseq, xm])

    # reshape back to spatial
    return layers.Reshape((H, W, C))(xseq)


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 4 — GAIN FUSION
# ─────────────────────────────────────────────────────────────────────────────

def gain_fusion(backbone_feat, cv_vec, H, W, C):
    """
    Projects SIFT+GLCM vector → spatial attention map.
    Multiplied by Gaussian lens-center prior (domain knowledge).
    Forces focus on lens region → directly reduces false negatives.
    """
    # classical CV → spatial attention
    cv_proj = layers.Dense(H * W, activation="sigmoid")(cv_vec)
    cv_proj = layers.Reshape((H, W, 1))(cv_proj)

    # fixed Gaussian lens-center prior
    y_lin = np.linspace(-1, 1, H, dtype=np.float32)
    x_lin = np.linspace(-1, 1, W, dtype=np.float32)
    xx, yy = np.meshgrid(x_lin, y_lin)
    prior  = np.exp(-(xx**2 + yy**2) / (2 * 0.35**2)).astype(np.float32)
    prior  = tf.constant(prior[np.newaxis, :, :, np.newaxis], dtype=tf.float32)

    # combine attention × prior
    attention = layers.Multiply()([cv_proj, prior])

    # apply to backbone
    attended = layers.Multiply()([backbone_feat, attention])

    # 1×1 conv fusion
    fused = layers.Concatenate()([backbone_feat, attended])
    fused = layers.Conv2D(C, (1,1), padding="same", use_bias=False)(fused)
    fused = layers.BatchNormalization()(fused)
    fused = layers.ReLU()(fused)

    return fused


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 5 — BUILD FULL MODEL
# ─────────────────────────────────────────────────────────────────────────────

def build_model():
    # inputs
    image_input   = Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image_input")
    cv_feat_input = Input(shape=(SIFT_GLCM_DIM,),        name="cv_feat_input")

    # multi-scale
    ms  = multi_scale_block(image_input)                  # (224,224,96)

    # project 96ch → 3ch for MobileNetV3
    ms  = layers.Conv2D(3, (1,1), padding="same", name="ms_proj")(ms)
    ms  = layers.Resizing(IMG_SIZE, IMG_SIZE)(ms)

    # MobileNetV3Large backbone
    backbone = MobileNetV3Large(
        input_shape = (IMG_SIZE, IMG_SIZE, 3),
        include_top = False,
        weights     = "imagenet"
    )
    for layer in backbone.layers[:-30]:
        layer.trainable = False
    for layer in backbone.layers[-30:]:
        layer.trainable = True

    bb_out = backbone(ms)                                 # (7,7,960)
    _, H, W, C = bb_out.shape

    # Swin block
    sw_out = swin_block(bb_out, num_heads=4)              # (7,7,960)

    # GAIN fusion
    fused  = gain_fusion(sw_out, cv_feat_input, H, W, C)  # (7,7,960)

    # classification head
    x = layers.GlobalAveragePooling2D()(fused)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(DROPOUT_RATE)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(DROPOUT_RATE)(x)
    out = layers.Dense(1, activation="sigmoid", name="cataract_prob")(x)

    return Model(
        inputs  = [image_input, cv_feat_input],
        outputs = out,
        name    = "CataractDetector_Hybrid"
    )


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 6 — DATA GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

class CataractDataGenerator(keras.utils.Sequence):

    def __init__(self, images, cv_feats, labels,
                 batch_size=BATCH_SIZE, augment=False):
        self.images     = images
        self.cv_feats   = cv_feats
        self.labels     = labels
        self.batch_size = batch_size
        self.augment    = augment
        self.indices    = np.arange(len(labels))

    def __len__(self):
        return int(np.ceil(len(self.labels) / self.batch_size))

    def __getitem__(self, idx):
        bi  = self.indices[idx * self.batch_size : (idx+1) * self.batch_size]
        img = self.images[bi].copy()
        cv  = self.cv_feats[bi]
        lbl = self.labels[bi]
        if self.augment:
            img = self._augment(img)
        return {"image_input": img, "cv_feat_input": cv}, lbl

    def on_epoch_end(self):
        np.random.shuffle(self.indices)

    def _augment(self, images):
        out = []
        for img in images:
            if np.random.random() > 0.5:
                img = img[:, ::-1, :]
            angle = np.random.uniform(-20, 20)
            M     = cv2.getRotationMatrix2D((IMG_SIZE//2, IMG_SIZE//2), angle, 1.0)
            u8    = (img * 255).astype(np.uint8)
            u8    = cv2.warpAffine(u8, M, (IMG_SIZE, IMG_SIZE),
                                   borderMode=cv2.BORDER_REFLECT)
            img   = u8.astype(np.float32) / 255.0
            img   = np.clip(img * np.random.uniform(0.8, 1.2), 0, 1)
            if np.random.random() > 0.5:
                c   = np.random.randint(5, 20)
                img = img[c:-c, c:-c, :]
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            out.append(img)
        return np.array(out, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 7 — CLASS WEIGHTS
# ─────────────────────────────────────────────────────────────────────────────

def compute_class_weights(labels):
    n0  = int(np.sum(labels == 0))
    n1  = int(np.sum(labels == 1))
    tot = len(labels)
    w0  = tot / (2.0 * n0)
    w1  = (tot / (2.0 * n1)) * 2.0    # ×2 false-negative penalty
    print(f"\n  Class weight — normal   : {w0:.3f}")
    print(f"  Class weight — cataract : {w1:.3f}  (FN penalty ×2)")
    return {0: w0, 1: w1}


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 8 — EVALUATE
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(model, val_gen, y_val, threshold=INFERENCE_THRESHOLD):
    print(f"\n[5/5] Evaluating (threshold={threshold})...")

    raw  = model.predict(val_gen, verbose=0).flatten()
    pred = (raw > threshold).astype(int)
    true = y_val.astype(int)

    tn, fp, fn, tp = confusion_matrix(true, pred).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    accuracy    = (tp + tn) / len(true)
    auc         = roc_auc_score(true, raw)

    print("\n  ┌──────────────────────────────────────────┐")
    print("  │           EVALUATION RESULTS             │")
    print("  ├──────────────────────────────────────────┤")
    print(f"  │  Accuracy    : {accuracy*100:6.2f}%                    │")
    print(f"  │  Sensitivity : {sensitivity*100:6.2f}%  ← KEY METRIC      │")
    print(f"  │  Specificity : {specificity*100:6.2f}%                    │")
    print(f"  │  AUC-ROC     : {auc:6.4f}                    │")
    print(f"  │  TP:{tp:3d}  FP:{fp:3d}  TN:{tn:3d}  FN:{fn:3d}               │")
    print("  └──────────────────────────────────────────┘\n")
    print(classification_report(true, pred, target_names=["Normal","Cataract"]))

    if sensitivity >= 0.95:
        print("  ✓  Target (95%) met!")
    elif sensitivity >= 0.90:
        print("  ~  Between 90-95% — try lowering threshold to 0.30")
    else:
        print("  ⚠  Below 90% — lower threshold or train more epochs")

    return {
        "accuracy":    round(float(accuracy),    4),
        "sensitivity": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "auc":         round(float(auc),         4),
        "threshold":   threshold,
        "TP": int(tp), "FP": int(fp),
        "TN": int(tn), "FN": int(fn)
    }


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "="*55)
    print("  Cataract Binary Detection — Hybrid Architecture")
    print("  MobileNetV3 + Swin + GAIN + SIFT/GLCM")
    print("="*55)

    os.makedirs(MODELS_DIR, exist_ok=True)

    # 1. load
    images, cv_feats, labels = load_dataset()

    # 2. split
    print("\n[2/5] Splitting dataset (80/20 stratified)...")
    (X_img_tr, X_img_val,
     X_cv_tr,  X_cv_val,
     y_tr,     y_val) = train_test_split(
        images, cv_feats, labels,
        test_size=0.20, random_state=42, stratify=labels
    )
    print(f"  Train : {len(y_tr)}  |  Val : {len(y_val)}")

    # 3. normalise classical features
    print("\n[3/5] Normalising SIFT+GLCM features...")
    scaler     = StandardScaler()
    X_cv_tr    = scaler.fit_transform(X_cv_tr)
    X_cv_val   = scaler.transform(X_cv_val)
    scaler_path = os.path.join(MODELS_DIR, "cv_scaler.pkl")
    joblib.dump(scaler, scaler_path)
    print(f"  Scaler saved → {scaler_path}")

    class_weights = compute_class_weights(y_tr)

    train_gen = CataractDataGenerator(
        X_img_tr, X_cv_tr, y_tr, BATCH_SIZE, augment=True)
    val_gen   = CataractDataGenerator(
        X_img_val, X_cv_val, y_val, BATCH_SIZE, augment=False)

    # 4. build + compile + train
    print("\n[4/5] Building model...")
    model = build_model()
    model.summary()

    model.compile(
        optimizer = Adam(learning_rate=LEARNING_RATE),
        loss      = "binary_crossentropy",
        metrics   = [
            "accuracy",
            keras.metrics.Recall(name="sensitivity"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.AUC(name="auc")
        ]
    )

    best_ckpt = os.path.join(MODELS_DIR, "best_binary_model.keras")
    callbacks = [
        EarlyStopping(
            monitor="val_loss", patience=8,
            restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.3,
            patience=4, min_lr=1e-7, verbose=1),
        ModelCheckpoint(
            filepath=best_ckpt, monitor="val_sensitivity",
            save_best_only=True, mode="max", verbose=1)
    ]

    print("\nTraining started...\n")
    model.fit(
        train_gen,
        validation_data = val_gen,
        epochs          = EPOCHS,
        callbacks       = callbacks,
        class_weight    = class_weights,
        verbose         = 1
    )

    # 5. evaluate + save
    metrics = evaluate(model, val_gen, y_val)

    final_path = os.path.join(MODELS_DIR, "binary_model.keras")
    model.save(final_path)
    print(f"\n  Model saved → {final_path}")

    info_path = os.path.join(MODELS_DIR, "binary_model_info.json")
    with open(info_path, "w") as f:
        json.dump({
            "model_path"    : final_path,
            "scaler_path"   : scaler_path,
            "threshold"     : INFERENCE_THRESHOLD,
            "classes"       : CLASSES,
            "img_size"      : IMG_SIZE,
            "sift_glcm_dim" : SIFT_GLCM_DIM,
            "metrics"       : metrics
        }, f, indent=2)
    print(f"  Info saved  → {info_path}")

    print("\n" + "="*55)
    print("  TRAINING COMPLETE")
    print(f"  Sensitivity : {metrics['sensitivity']*100:.2f}%")
    print(f"  AUC-ROC     : {metrics['auc']:.4f}")
    print(f"  Threshold   : {INFERENCE_THRESHOLD}")
    print("="*55 + "\n")


if __name__ == "__main__":
    main()