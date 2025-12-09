from transformers import AutoModel, AutoTokenizer,RobertaTokenizer, RobertaModel
import torch
import torch.nn as nn
from code_pre import code_pre
import os
from PhpDataSet import PhpDataset
from torch.utils.data import DataLoader

model_id = 3
net_id = 1
dataset_bili = 0.8
cuda = 2
device = f'cuda:{cuda}'

Model_list = ['xlnet-base-cased','bert-base-uncased','gpt2','codebert-base']
Network_list = ['BERTClassifer','CodeBERTClassifer','GRUClassifer','TextCNNClassifer']
Pre_train_Model_Path = r'/data176/.run/root/mypath/models/'+Model_list[model_id]
dataset_file_path = r'/data176/.run/root/mypath/datasets/PHP-Vulnerability-test-suite-master/'
tmp_model_name = Pre_train_Model_Path.split(r'/')
dataset_file_path = r'/data176/.run/root/mypath/datasets/PHP-Vulnerability-test-suite-master/'

class CodeBERTClassifer(torch.nn.Module):
    def __init__(self):
        super(CodeBERTClassifer, self).__init__()
        #self.transformer = AutoModel.from_pretrained(Pre_train_Model_Path).to(device)
        self.transformer = RobertaModel.from_pretrained(Pre_train_Model_Path).to(device)
        self.fc = nn.Linear(768, 768)
        self.activ = nn.Tanh()
        self.drop = nn.Dropout(0.6)
        self.classifier = nn.Linear(768, 2)
        self.bn1 = nn.BatchNorm1d(768)
        self.bn2 = nn.BatchNorm1d(768)
        self.name = 'CodeBERTClassifer'

    def forward(self, ids, mask, token_type_ids):
        h = self.transformer(ids, attention_mask=mask, token_type_ids=token_type_ids)
        h = h['pooler_output']
        h = self.fc(h)
        pooled_h = self.activ(h)
        logits = self.classifier(self.drop(pooled_h))
        return logits
    
    def name(self):
        return 'CodeBERTClassifer'
    
def php2vec(filename):
    #tokenizer = AutoTokenizer.from_pretrained(Pre_train_Model_Path)
    tokenizer = RobertaTokenizer.from_pretrained(Pre_train_Model_Path)
    with open(filename,'r') as fp:
        php = fp.read()
    php = code_pre(php)
    inputs = tokenizer.encode_plus(
        php,
        None,
        add_special_tokens=True,
        max_length=512,
        padding='max_length',
        return_token_type_ids=True,
        truncation=True,
    )
    # 提取编码后的输入标记ID、注意力掩码和token类型ID
    input_ids = inputs['input_ids']
    attention_mask = inputs['attention_mask']
    token_type_ids = inputs["token_type_ids"]
    return {
        'input_ids': torch.tensor(input_ids, dtype=torch.long),  # 输入标记ID
        'attention_mask': torch.tensor(attention_mask, dtype=torch.long),  # 注意力掩码
        'token_type_ids': torch.tensor(token_type_ids, dtype=torch.long),  # token类型ID
    }
    
model = CodeBERTClassifer().to(device)#将模型移动至GPU上
model.load_state_dict(torch.load("/data176/.run/root/prj/static_bert_analysis/models/codebert-base_CodeBERTClassifer_cls_model_9.pth"))
model = model.to(device)#将模型移动至GPU上

Negative_Dir_lst = []#阴性
Positive_Dir_lst = []#阳性
ok = os.walk(dataset_file_path)
for i in ok:
    if 'safe' in str(i[0]):
        if 'unsafe' in str(i[0]):
            Positive_Dir_lst.append(i[0])
        else:
            Negative_Dir_lst.append(i[0])
Negative_File_lst = []
Positive_File_lst = []

for i in Negative_Dir_lst:
    ok = os.listdir(i)
    for j in ok:
        Negative_File_lst.append(i+'/'+j)
        
for i in Positive_Dir_lst:
    ok = os.listdir(i)
    for j in ok:
        Positive_File_lst.append(i+'/'+j)

batch_size = 1
dataset = PhpDataset()
length = len(dataset)
train_size = int(0.9 * length)
validate_size = length - train_size
train_set, validate_set = torch.utils.data.random_split(dataset, [train_size, validate_size])

training_loader = DataLoader(dataset=train_set, batch_size=batch_size, shuffle=True, num_workers=36, drop_last=True)


ots_lst = []
lbl_lst = []

for _,data in enumerate(training_loader,0):
    with torch.no_grad():
        model.eval()
        label = data['label']
        label = label.view(-1, 1)
        label = torch.LongTensor(label)
        input_ids = data['input_ids'].to(device, dtype=torch.long)
        attention_mask = data['attention_mask'].to(device, dtype=torch.long)
        token_type_ids = data['token_type_ids'].to(device, dtype=torch.long)
        label = label.to(device, dtype=torch.float)
        # print(label)
        outputs = model(input_ids, attention_mask, token_type_ids)
        outputs = outputs.max(1)[1]
        ots_lst.append(outputs)
        lbl_lst.append(label)
    
counter = 0
for i in range(len(ots_lst)):
    for j in range(len(lbl_lst[i])):
        if int(lbl_lst[i][j]) == int(ots_lst[i][j]):
            counter = counter + 1
print(counter,len(ots_lst)*batch_size,counter/len(ots_lst)/batch_size)