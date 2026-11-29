import os
import numpy as np
from datasets import load_dataset, load_from_disk
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegressionCV

# macro-f1 and AUROC
from sklearn.metrics import f1_score, roc_auc_score

out_of_scope_value = -1

# Download dataset once and take from local version
DATA_DIR = "clinc150_local"

if os.path.exists(DATA_DIR):
    dataset = load_from_disk(DATA_DIR)
else:
    dataset = load_dataset("DeepPavlov/clinc150")  # returns a DatasetDict with all splits
    dataset.save_to_disk(DATA_DIR)

MODEL_DIR = "minilm_local"

if os.path.exists(MODEL_DIR):
    encoder = SentenceTransformer(MODEL_DIR)
else:
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    encoder.save(MODEL_DIR)

model = LogisticRegressionCV(
    Cs=[1, 10, 100],     # fewer candidates than the default 10
    cv=3,
    scoring="accuracy",  # silences the scoring FutureWarning
    l1_ratios=(0,),      # silences the l1_ratios FutureWarning
    use_legacy_attributes=False,
    max_iter=1000,
    n_jobs=1,            # more jobs = more copies in RAM
)


def load_split(split):
    # Returns (utterances, labels as np.array with None -> -1)
    labels = np.array([out_of_scope_value if l is None else l for l in split["label"]])
    return split["utterance"], labels


# applies sentence transformer to dataset
def embed(utterances, **kwargs):
    return encoder.encode(utterances, batch_size=64, **kwargs)


train_utterances, training_labels = load_split(dataset["train"])
validation_utterances, validation_labels = load_split(dataset["validation"])
test_utterances, test_labels = load_split(dataset["test"])

# train in-scope (ignores -1 oos values)
in_scope_mask = training_labels != out_of_scope_value
in_scope_training_utterances = [u for u, keep in zip(train_utterances, in_scope_mask) if keep]
in_scope_training_labels = training_labels[in_scope_mask]

training_weighted_utterances = embed(in_scope_training_utterances, show_progress_bar=True)

# trains model on dataset
model.fit(training_weighted_utterances, in_scope_training_labels)

# Prints all statistics for one split. `probability` is model.predict_proba output
def evaluate(name, utterances, labels, probability, threshold, n_show=10):
    confidence = probability.max(axis=1)
    is_oos = labels == out_of_scope_value
    accepted = confidence >= threshold

    # the four sets
    tp = (~is_oos & accepted).sum()    # in-scope, accepted
    fn = (~is_oos & ~accepted).sum()   # in-scope, rejected
    fp = (is_oos & accepted).sum()     # out-of-scope, accepted
    tn = (is_oos & ~accepted).sum()    # out-of-scope, rejected

    def safe_div(a, b):
        return float(a / b) if b else 0.0

    # the model's top intent for each query, then reject low-confidence ones as -1
    top_intent = model.classes_[probability.argmax(axis=1)]
    final_pred = np.where(accepted, top_intent, out_of_scope_value)

    print(f"\n===== {name} (threshold = {threshold:.4f}) =====")
    print("TP:", tp, "FN:", fn)
    print("FP:", fp, "TN:", tn)
    print(f"accuracy:    {safe_div(tp + tn, tp + tn + fp + fn):.4f}")
    print(f"precision:   {safe_div(tp, tp + fp):.4f}")
    print(f"recall:      {safe_div(tp, tp + fn):.4f}")
    print(f"specificity: {safe_div(tn, tn + fp):.4f}")

    # Macro-F1, how well it classifies all intents
    print(f"macro-F1:    {f1_score(labels, final_pred, average='macro'):.4f}")

    # OOS AUROC, how well the confidence scores in/out of scope queries
    print(f"OOS AUROC:   {roc_auc_score(is_oos, 1 - confidence):.4f}")

    # look at the most confident false positives
    fp_idx = np.where(is_oos & accepted)[0]
    fp_idx = fp_idx[np.argsort(-confidence[fp_idx])][:n_show]
    for i in fp_idx:
        print(f"{confidence[i]:.2f}  {utterances[i]!r}")


# Repeat for validation set
validation_weighted_utterances = embed(validation_utterances)

validation_probability = model.predict_proba(validation_weighted_utterances)  # produces array of probabilities for each class
validation_confidence = validation_probability.max(axis=1)

# confidences split by true label, sorted
prob_of_in_scope_validation = np.sort(validation_confidence[validation_labels != out_of_scope_value])
prob_of_out_scope_validation = np.sort(validation_confidence[validation_labels == out_of_scope_value])
threshold = float(np.quantile(prob_of_in_scope_validation, 0.05))

evaluate("validation", validation_utterances, validation_labels, validation_probability, threshold)

# Repeat for test set (same threshold, picked from validation only)
test_weighted_utterances = embed(test_utterances)
test_probability = model.predict_proba(test_weighted_utterances)

evaluate("test", test_utterances, test_labels, test_probability, threshold)


### Old Code ###

# import numpy as np
# import snntorch
# import torch

# from datasets import load_dataset

# from sentence_transformers import SentenceTransformer
# from sklearn.linear_model import LogisticRegressionCV

# import os
# from datasets import load_dataset, load_from_disk, DatasetDict

# # macro-f1 and AUROC
# from sklearn.metrics import f1_score, roc_auc_score

# # Download dataset once and take from local version
# DATA_DIR = "clinc150_local"

# if os.path.exists(DATA_DIR):
#     dataset = load_from_disk(DATA_DIR)
# else:
#     dataset = load_dataset("DeepPavlov/clinc150")  # returns a DatasetDict with all splits
#     dataset.save_to_disk(DATA_DIR)

# train_set, validation_set, test_set = dataset["train"], dataset["validation"], dataset["test"]

# MODEL_DIR = "minilm_local"

# if os.path.exists(MODEL_DIR):
#     encoder = SentenceTransformer(MODEL_DIR)
# else:
#     encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
#     encoder.save(MODEL_DIR)
    
# model = LogisticRegressionCV(
#     Cs=[1, 10, 100],     # fewer candidates than the default 10
#     cv=3,
#     scoring="accuracy",  # silences the scoring FutureWarning
#     l1_ratios=(0,),      # silences the l1_ratios FutureWarning
#     use_legacy_attributes=False,
#     max_iter=1000,
#     n_jobs=1,            # more jobs = more copies in RAM
# )

# out_of_scope_value = -1
# training_labels = [out_of_scope_value if label is None else label for label in train_set["label"]]
# training_utterances = train_set["utterance"]

# # train in-scope (ignores -1 oos values)
# in_scope_training_utterances = [training_utterances[i] for i in range(len(training_utterances)) 
#                                         if training_labels[i] != out_of_scope_value]
# in_scope_training_labels = [label for label in training_labels if label != out_of_scope_value]

# #applies sentence transformer to dataset
# training_weighted_utterances = encoder.encode(in_scope_training_utterances, batch_size=64, show_progress_bar=True)

# # trains model on dataset
# model.fit(training_weighted_utterances, in_scope_training_labels)

# # Repeat for validation set
# validation_labels = [out_of_scope_value if label is None else label for label in validation_set["label"]]
# validation_utterances = validation_set["utterance"]
# validation_weighted_utterances = encoder.encode(validation_utterances, batch_size=64)


# validation_probability = model.predict_proba(validation_weighted_utterances) # produces array of probabilities for each class 
# validation_confidence = [float(max(validation_probability[i])) for i in range(len(validation_labels))]

# # confidences split by true label, sorted
# prob_of_in_scope_validation = sorted(
#     validation_confidence[i]
#     for i in range(len(validation_labels))
#     if validation_labels[i] != out_of_scope_value
# )
# prob_of_out_scope_validation = sorted(
#     validation_confidence[i]
#     for i in range(len(validation_labels))
#     if validation_labels[i] == out_of_scope_value
# )
# threshold = float(np.quantile(prob_of_in_scope_validation, 0.05))

# # the four sets (stored as query indices so you can look up the text later)
# true_positive = []   # in-scope, accepted
# false_negative = []  # in-scope, rejected
# false_positive = []  # out-of-scope, accepted
# true_negative = []   # out-of-scope, rejected

# for i in range(len(validation_labels)):
#     is_in_scope = validation_labels[i] != out_of_scope_value
#     accepted = validation_confidence[i] >= threshold

#     if is_in_scope and accepted:
#         true_positive.append(i)
#     elif is_in_scope and not accepted:
#         false_negative.append(i)
#     elif not is_in_scope and accepted:
#         false_positive.append(i)
#     else:
#         true_negative.append(i)


# print("TP:", len(true_positive), "FN:", len(false_negative))
# print("FP:", len(false_positive), "TN:", len(true_negative))

# # look at the most confident false positives
# for i in sorted(false_positive, key=lambda i: -validation_confidence[i])[:10]:
#     print(f"{validation_confidence[i]:.2f}  {validation_utterances[i]!r}")

# TP = len(true_positive)
# FN = len(false_negative)
# FP = len(false_positive)
# TN = len(true_negative)

# def safe_div(a, b):
#     return a / b if b else 0.0

# accuracy    = safe_div(TP + TN, TP + TN + FP + FN)
# precision   = safe_div(TP, TP + FP)
# recall      = safe_div(TP, TP + FN)
# specificity = safe_div(TN, TN + FP)

# print(f"threshold:   {threshold}")
# print(f"accuracy:    {accuracy:.4f}")
# print(f"precision:   {precision:.4f}")
# print(f"recall:      {recall:.4f}")
# print(f"specificity: {specificity:.4f}")


# val_y = np.asarray(validation_labels)
# conf = np.asarray(validation_confidence)

# # the model's top intent for each query, then reject low-confidence ones as -1
# top_intent = model.classes_[validation_probability.argmax(axis=1)]
# final_pred = np.where(conf >= threshold, top_intent, out_of_scope_value)

# # Macro-F1, how well it classifies all intents
# macro_f1 = f1_score(val_y, final_pred, average="macro")
# print(f"macro-F1:  {macro_f1:.4f}")

# # OOS AUROC, how well the confidence scores in/out of scope queries
# is_oos = (val_y == out_of_scope_value)
# oos_auroc = roc_auc_score(is_oos, 1 - conf)
# print(f"OOS AUROC: {oos_auroc:.4f}")

# # Do later at the end after tuning & everything
# # Repeat for test set
# test_labels = [out_of_scope_value if label is None else label for label in validation_set["label"]]
# test_utterances = test_set["utterance"]
# test_weighted_utterances = encoder.encode(test_utterances, batch_size=64)

# # TO DO
# # test set
# # repeat for TFIDF version