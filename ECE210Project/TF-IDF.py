import numpy
import snntorch
import torch

from datasets import load_dataset

from sklearn.feature_extraction.text import TfidfVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegressionCV


#loads datasets with specfic splits for training, validation, and testing
train_set = load_dataset("DeepPavlov/clinc150", split="train")
validation_set = load_dataset("DeepPavlov/clinc150", split="validation")
test_set = load_dataset("DeepPavlov/clinc150", split="test")
print(train_set)

# tfidf = TfidfVectorizer(ngram_range=(1,5), max_features=500000)
# model = LogisticRegressionCV()

tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,            # drop n-grams that appear only once
    max_features=30000,
    sublinear_tf=True,
)

model = LogisticRegressionCV(
    Cs=[1, 10, 100],     # fewer candidates than the default 10
    cv=3,
    scoring="accuracy",  # silences the scoring FutureWarning
    l1_ratios=(0,),      # silences the l1_ratios FutureWarning
    use_legacy_attributes=False,
    max_iter=1000,
    n_jobs=1,            # more jobs = more copies in RAM
)

#training_utterances = [utterance for utterance, label in train_set]
#training_labels = [label for utterance, label in train_set]

train_set = train_set.filter(lambda row: row["label"] is not None)
training_utterances = train_set["utterance"]
training_labels = train_set["label"]

# from collections import Counter
# print(Counter(type(l) for l in training_labels))
# print(train_set[0])
# print(train_set.features)
#applies tfidf to dataset
training_weighted_utterances = tfidf.fit_transform(training_utterances)
# print(training_weighted_utterances)
# trains model on dataset
model.fit(training_weighted_utterances, training_labels)

validation_set = validation_set.filter(lambda row: row["label"] is not None)
validation_utterances = validation_set["utterance"]
validation_labels = validation_set["label"]

# validation_utterances = [utterance for utterance, label in validation_set]
# validation_labels = [label for utterance, label in validation_set]
validation_weighted_utterances = tfidf.transform(validation_utterances)

# scores the model based on accuracy
test_score = model.score(validation_weighted_utterances, validation_labels)

print(test_score)
