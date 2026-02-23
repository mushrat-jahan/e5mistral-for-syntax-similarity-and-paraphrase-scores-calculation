import torch
import torch.nn.functional as F  
import pandas as pd
from torch import Tensor
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

# ========== Data loading and cleaning ==========
df = pd.read_csv('/file.csv')
print(f"Total pairs before cleaning: {len(df)}")

# Drop rows with null values in the required columns
df = df.dropna(subset=['text', 'paraphrased'])
df = df.reset_index(drop=True)
print(f"Total pairs after dropping nulls: {len(df)}")

###############Model##########
model_name = "intfloat/e5-mistral-7b-instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)
model.eval()
print(" Model loaded")

# Last token pooling function
def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1] 
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device), 
            sequence_lengths
        ]

# Encode function
def encode_texts(texts, prefix="query: ", max_length=512):
    prefixed = [prefix + str(t) for t in texts]  
    
    batch = tokenizer(
        prefixed,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    batch = {k: v.to(model.device) for k, v in batch.items()}
    
    with torch.no_grad():
        outputs = model(**batch)
        embeddings = last_token_pool(outputs.last_hidden_state, batch["attention_mask"])
        embeddings = F.normalize(embeddings, p=2, dim=1)
    return embeddings 

# Batch scoring
def compute_paraphrase_scores(df, batch_size=32):
    all_scores = []
    texts = df['text'].tolist()
    paraphrases = df['paraphrased'].tolist()
    
    print(f"Computing scores for {len(texts)} pairs...")
    
    for i in tqdm(range(0, len(texts), batch_size)):
        text_batch = texts[i:i+batch_size]
        para_batch = paraphrases[i:i+batch_size]
        
        text_emb = encode_texts(text_batch, prefix="query: ")
        para_emb = encode_texts(para_batch, prefix="query: ")  
        
        scores = (text_emb * para_emb).sum(dim=1) * 100
        all_scores.extend(scores.cpu().tolist())
    
    return all_scores


# ========== Compute scores for all rows ==========
test_scores = compute_paraphrase_scores(df, batch_size=32)
df['Score'] = test_scores

# ========== Save results ==========
df.to_csv('output.csv', index=False, encoding='utf-8-sig')
print("\n saved")

# ========== Summary ==========

print("\n Top 5 highest scores:")
print(df.nlargest(5, 'Score')[['text', 'paraphrased', 'Score']])

print("\n Bottom 2 lowest scores:")
print(df.nsmallest(2, 'Score')[['text', 'paraphrased', 'Score']])