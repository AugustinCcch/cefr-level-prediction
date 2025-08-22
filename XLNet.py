import logging
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import XLNetTokenizer, XLNetForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset
import torch
from sklearn.metrics import accuracy_score, f1_score
import os
import numpy as np 

# Improved logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.encodings = tokenizer(texts, truncation=True, padding='max_length', max_length=max_length, return_tensors='pt')
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx].clone().detach() for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

# Setting up the device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print('c parti')
# Load and preprocess the data
data = pd.read_csv('X_y_train.csv')
train_data, eval_data = train_test_split(data, test_size=0.2)
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained('xlnet-base-cased')
max_length = 128
label_encoder = LabelEncoder()

train_dataset = TextDataset(train_data['text'].tolist(), label_encoder.fit_transform(train_data['level']), tokenizer, max_length)
eval_dataset = TextDataset(eval_data['text'].tolist(), label_encoder.transform(eval_data['level']), tokenizer, max_length)

# Model initialization
model = XLNetForSequenceClassification.from_pretrained('xlnet-base-cased', num_labels=len(label_encoder.classes_)).to(device)

# Training arguments with checkpointing
output_dir = './results'
training_args = TrainingArguments(
    output_dir=output_dir,
    num_train_epochs=4,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=64,
    warmup_steps=500,
    weight_decay=0.01,
    learning_rate=5e-5,
    logging_dir='./logs',
    logging_steps=10,
    save_steps=4000,
    evaluation_strategy="epoch"
)

# Check for previous checkpoints
checkpoint = None
if os.path.exists(output_dir):
    checkpoints = [os.path.join(output_dir, d) for d in os.listdir(output_dir) if os.path.isdir(os.path.join(output_dir, d))]
    if checkpoints:
        checkpoint = max(checkpoints, key=os.path.getmtime)
        logging.info(f"Resuming training from checkpoint: {checkpoint}")
    else:
        logging.info("No checkpoints found, starting training from scratch")

# Trainer initialization
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    compute_metrics=lambda p: {'accuracy': accuracy_score(p.label_ids, np.argmax(p.predictions, axis=1)),
                               'f1_score': f1_score(p.label_ids, np.argmax(p.predictions, axis=1), average='weighted')}
)

# Train the model
trainer.train(checkpoint)
logging.info("Model training completed")

# Predict on test data
X_test_data = pd.read_csv('X_test.csv')
test_texts = X_test_data['text'].tolist()
test_encodings = tokenizer(test_texts, truncation=True, padding='max_length', max_length=max_length, return_tensors='pt').to(device)

model.eval()
predictions = []
for i in range(len(test_texts)):
    logging.info(f"Predicting text {i}")
    inputs = {key: val[i].unsqueeze(0).to(device) for key, val in test_encodings.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    predictions.append(logits.argmax(-1).cpu().item())

decoded_predictions = label_encoder.inverse_transform(predictions)
    
submission = pd.DataFrame({'Id': X_test_data.index, 'level': decoded_predictions})
submission.to_csv('XLNet_submission.csv', index=False)
logging.info("Submission file created")
