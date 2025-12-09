import torch
import torch.nn as nn
from transformers import AdamW, AutoModel, AutoTokenizer, AutoConfig
import transformers
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier

from modelconfig import *

class BERTClassifer(torch.nn.Module):
    def __init__(self):
        super(BERTClassifer, self).__init__()
        self.l1 = AutoModel.from_pretrained(Pre_train_Model_Path).cuda()
        self.l2 = torch.nn.Dropout(0.3)
        self.l3 = torch.nn.Linear(768, 2)
        self.name = 'BERTClass'

    def forward(self, ids, mask, token_type_ids):
        '''o = self.l1(ids, attention_mask=mask, token_type_ids=token_type_ids)
        # print(o['last_hidden_state'].size())
        # print(o['pooler_output'].size())
        output_2 = self.l2(o['pooler_output'])
        output_2 = output_2.view(-1, 768)
        output = self.l3(output_2)
        return output'''
        o = self.l1(ids, attention_mask=mask, token_type_ids=token_type_ids)
        pooled_h = torch.mean(o['last_hidden_state'], dim=1)
        output_2 = self.l2(pooled_h)
        output_2 = output_2.view(-1, 768)
        output = self.l3(output_2)
        return output
    
    def name(self):
        return 'BERTClass'

class CodeBERTClassifer(torch.nn.Module):
    def __init__(self):
        super(CodeBERTClassifer, self).__init__()
        self.transformer = AutoModel.from_pretrained(Pre_train_Model_Path).cuda()
        self.fc = nn.Linear(768, 768)
        self.activ = nn.Tanh()
        self.drop = nn.Dropout(0.6)
        self.classifier = nn.Linear(768, 2)
        self.bn1 = nn.BatchNorm1d(768)
        self.bn2 = nn.BatchNorm1d(768)
        self.name = 'CodeBERTClassifer'

    def forward(self, ids, mask, token_type_ids):
        h = self.transformer(ids, attention_mask=mask, token_type_ids=token_type_ids)
        # only use the first h in the sequence
        # print(h['last_hidden_state'].size())
        h = h['pooler_output']

        # h = self.bn1(h)
        h = self.fc(h)
        # h = self.bn2(h)
        # h = nn.BatchNorm2d(h)
        pooled_h = self.activ(h)
        logits = self.classifier(self.drop(pooled_h))
        return logits
        # return F.log_softmax(logits)
    
    def name(self):
        return 'CodeBERTClassifer'
#LSTM
class GRUClassifer(torch.nn.Module):
    def __init__(self):
        super(GRUClassifer, self).__init__()
        self.encode = AutoModel.from_pretrained(Pre_train_Model_Path).cuda()

        self.GRU = nn.LSTM(768, 64, 2, batch_first=True)
        self.fc = nn.Linear(768, 768)
        self.activ = nn.ReLU()
        self.drop = nn.Dropout(0.1)
        self.classifier = nn.Linear(768, 2)
        self.name = 'GRUClassifer'

    def forward(self, ids, mask, token_type_ids):
        h = self.encode(ids, attention_mask=mask, token_type_ids=token_type_ids)
        # only use the first h in the sequence
        pooled_h = self.activ(h['pooler_output'])
        lstm_output, _ = self.GRU(pooled_h.unsqueeze(1))
        logits = self.classifier(self.drop(pooled_h))
        return logits
    
    def name(self):
        return 'GRUClassifer'

class TextCNNClassifer(torch.nn.Module):
    def __init__(self):
        super(TextCNNClassifer, self).__init__()
        self.encode = AutoModel.from_pretrained(Pre_train_Model_Path).cuda()

        self.convs = nn.ModuleList(
            [nn.Conv2d(1, 256, (k, 768)) for k in (1, 2, 3, 4, 6, 8)])
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(256 * len((1, 2, 3, 4, 6, 8)), 2)
        self.name = 'TextCNNClassifer'

    def conv_and_pool(self, x, conv):
        x = F.relu(conv(x)).squeeze(3)
        x = F.max_pool1d(x, x.size(2)).squeeze(2)
        return x

    def forward(self, ids, mask, token_type_ids):
        h = self.encode(ids, attention_mask=mask, token_type_ids=token_type_ids)
        # only use the first h in the sequence
        out = h['last_hidden_state']
        out = out.unsqueeze(1)
        out = torch.cat([self.conv_and_pool(out, conv) for conv in self.convs], 1)
        out = self.dropout(out)
        out = self.fc(out)

        return out
    
    def name(self):
        return 'TextCNNClassifer'

class BERT_RandomForestClassifier:
    def __init__(self, num_trees=100):
        self.tokenizer = AutoTokenizer.from_pretrained(Pre_train_Model_Path)
        self.bert_model = AutoModel.from_pretrained(Pre_train_Model_Path)
        self.num_trees = num_trees
        self.rf_model = RandomForestClassifier(n_estimators=num_trees)
        self.name = 'RandomForestClassifier'

    def extract_bert_embeddings(self, text):
        inputs = self.tokenizer(text, return_tensors='pt', padding=True, truncation=True)
        with torch.no_grad():
            outputs = self.bert_model(**inputs)
        embeddings = outputs.pooler_output
        return embeddings.numpy()

    def train(self, X_train_texts, y_train):
        X_train_embeddings = [self.extract_bert_embeddings(text) for text in X_train_texts]
        X_train_embeddings = [emb.squeeze(0) for emb in X_train_embeddings]
        self.rf_model.fit(X_train_embeddings, y_train)

    def predict(self, X_test_texts):
        X_test_embeddings = [self.extract_bert_embeddings(text) for text in X_test_texts]
        X_test_embeddings = [emb.squeeze(0) for emb in X_test_embeddings]
        return self.rf_model.predict(X_test_embeddings)

# class TCodeBERTClassifer(torch.nn.Module):
#     def __init__(self):
#         super(TCodeBERTClassifer, self).__init__()
#         self.encode = RobertaModel.from_pretrained(Pre_train_Model_Path).cuda()
#
#         self.decoder_layer = nn.TransformerDecoderLayer(d_model=768, nhead=12)
#         self.decode = nn.TransformerDecoder(self.decoder_layer, num_layers=2)
#
#         self.fc = nn.Linear(768, 768)
#         self.activ = nn.Tanh()
#         self.drop = nn.Dropout(0.3)
#         self.classifier = nn.Linear(768, 1)
#
#     def forward(self, ids, mask, token_type_ids):
#         h = self.transformer(ids, attention_mask=mask, token_type_ids=token_type_ids)
#         # only use the first h in the sequence
#         pooled_h = self.activ(h['pooler_output'])
#         logits = self.classifier(self.drop(pooled_h))
#         return logits

if __name__ == '__main__':
    model = BERTClassifer()
    model()