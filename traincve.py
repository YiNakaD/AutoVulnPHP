import torch
from torch.utils.data import DataLoader
import numpy as np
from sklearn import metrics
from matplotlib import pyplot as plt

from PhpDataSet import PhpDataset_cve
import torch.nn.functional as F
import torch
import torch.nn as nn
from transformers import AdamW, AutoModel, AutoTokenizer, AutoConfig
import transformers
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
import modelconfig
Model_list = ['xlnet-base-cased','bert-base-uncased','gpt2','codeberta-small-v1','codebert-base']
Network_list = ['BERTClassifer','CodeBERTClassifer','GRUClassifer','TextCNNClassifer']

model_id = 3
net_id = 1
dataset_bili = 0.8
cuda = 4

Pre_train_Model_Path = r'/data176/.run/root/mypath/models/'+Model_list[model_id]
dataset_file_path = r'/data176/.run/root/mypath/datasets/PHP-Vulnerability-test-suite-master/'
tmp_model_name = Pre_train_Model_Path.split(r'/')
use_pre_train_model_name = tmp_model_name[-1] if tmp_model_name[-1] != '' else tmp_model_name[-2]

outputs_and_label_lst = []

def wrtie_lst2_file(filename,lst):
    with open(filename,'w') as fp:
        fp.write(str(lst)[2:-2].replace('), (','\n'))
    
device = f'cuda:{cuda}' if torch.cuda.is_available() else 'cpu'
#device = 'cpu'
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

class CodeBERTClassifer(torch.nn.Module):
    def __init__(self):
        super(CodeBERTClassifer, self).__init__()
        self.transformer = AutoModel.from_pretrained(Pre_train_Model_Path).to(device)
        self.fc = nn.Linear(768, 768)
        self.activ = nn.Tanh()
        self.drop = nn.Dropout(0.6)
        self.classifier = nn.Linear(768, 2)
        self.bn1 = nn.BatchNorm1d(768)
        self.bn2 = nn.BatchNorm1d(768)
        self.name = 'CodeBERTClassifer'

    def forward(self, ids, mask, token_type_ids):
        '''h = self.transformer(ids, attention_mask=mask, token_type_ids=token_type_ids)
        h = h['pooler_output']
        h = self.fc(h)
        pooled_h = self.activ(h)
        logits = self.classifier(self.drop(pooled_h))
        return logits'''
        o = self.transformer(ids, attention_mask=mask, token_type_ids=token_type_ids)
        pooled_h = torch.mean(o['last_hidden_state'], dim=1)
        logits = self.classifier(self.drop(pooled_h))
        return logits
    
    def name(self):
        return 'CodeBERTClassifer'
#LSTM
class GRUClassifer(torch.nn.Module):
    def __init__(self):
        super(GRUClassifer, self).__init__()
        self.encode = AutoModel.from_pretrained(Pre_train_Model_Path).to(device)

        self.GRU = nn.LSTM(768, 64, 2, batch_first=True)
        self.fc = nn.Linear(768, 768)
        self.activ = nn.ReLU()
        self.drop = nn.Dropout(0.1)
        self.classifier = nn.Linear(768, 2)
        self.name = 'GRUClassifer'

    def forward(self, ids, mask, token_type_ids):
        h = self.encode(ids, attention_mask=mask, token_type_ids=token_type_ids)
        # only use the first h in the sequence
        pooled_h = torch.mean(h['last_hidden_state'], dim=1)
        lstm_output, _ = self.GRU(pooled_h.unsqueeze(1))
        logits = self.classifier(self.drop(pooled_h))
        return logits
    
    def name(self):
        return 'GRUClassifer'

class TextCNNClassifer(torch.nn.Module):
    def __init__(self):
        super(TextCNNClassifer, self).__init__()
        self.encode = AutoModel.from_pretrained(Pre_train_Model_Path).to(device)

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
if __name__ == '__main__':
    print(use_pre_train_model_name)
#损失函数
def loss_fn(outputs, label):
    return torch.nn.BCEWithLogitsLoss()(outputs, label)

#标签平滑,减少过拟合风险
def label_smoothing(inputs, epsilon=0.1):
    # V = inputs.size().as_list()[-1]  # number of channels
    return ((1 - epsilon) * inputs) + (epsilon / 2)

def write_to_file(filename, lst):
    with open(filename,'w') as fp:
        fp.write(str(lst)[1:-1])

#训练函数,跑一个epoch
def train(epoch):
    model.train()
    for _, data in enumerate(training_loader, 0):
        label = data['label']
        label = label.view(-1, 1)
        label = torch.LongTensor(label)
        label = torch.zeros(batch_size, 2).scatter_(1, label, 1)

        input_ids = data['input_ids'].to(device, dtype=torch.long)
        attention_mask = data['attention_mask'].to(device, dtype=torch.long)
        token_type_ids = data['token_type_ids'].to(device, dtype=torch.long)
        label = label.to(device, dtype=torch.float)
        label = label_smoothing(label)
        # print(label)
        outputs = model(input_ids, attention_mask, token_type_ids)
        optimizer.zero_grad()
        # print(outputs)
        loss = loss_fn(outputs, label)
        # print(outputs, label)
        # loss.backward()

        # loss_list.append(loss.cpu().detach().numpy().tolist())
        # acc_list.append()
        # print(loss_list)
        pred_choice = outputs.max(1)[1]
        label = label.max(1)[1]
        # print(pred_choice, label)
        correct = pred_choice.eq(label).cpu().sum()
        #print('[%d: %d/%d] train loss: %f accuracy: %f' % (epoch, _, num_batch, loss.item(), correct.item() / float(batch_size)))
        loss_list.append(loss.item())
        acc_list.append(correct.item() / float(batch_size))
        if _ % 10 == 0:
            # print(f'Epoch: {epoch}, Loss:  {loss.item()}')
            # detect_cpu_mem()
            j, data = next(enumerate(val_loader, 0))
            # print(j, data)
            label = data['label']
            label = label.view(-1, 1)
            label = torch.LongTensor(label)
            label = torch.zeros(batch_size, 2).scatter_(1, label, 1)

            input_ids = data['input_ids'].to(device, dtype=torch.long)
            attention_mask = data['attention_mask'].to(device, dtype=torch.long)
            token_type_ids = data['token_type_ids'].to(device, dtype=torch.long)
            target = label.to(device, dtype=torch.float)
            pred = model(input_ids, attention_mask, token_type_ids)
            # print(pred, target)

            loss = loss_fn(pred, target)
            pred_choice = pred.max(1)[1]
            target = target.max(1)[1]
            correct = pred_choice.eq(target).cpu().sum()
            print('[%d: %d/%d] %s loss: %f accuracy: %f' % (epoch, _, num_batch, blue('val'), loss.item(), correct.item() / float(batch_size)))
            # loss_list_val = []
            # acc_list_val = []
            loss_list_val.append(loss.item())
            acc_list_val.append(correct.item() / float(batch_size))


        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # scheduler.step()
    #print('%s/%s_cls_model_%d.pth' % ('model',model.name,epoch))
    torch.save(model.state_dict(), '%s/%s_%s_cls_model_%d.pth' % ('/data176/.run/root/prj/static_bert_analysis/models',use_pre_train_model_name,model.name,epoch))#这里和上面使用model.DataParallel的多个GPU训练相关

def validation(epoch,dataset_bili):
    model.eval()
    outputs_and_label_lst = []
    with torch.no_grad():
        for _, data in enumerate(testing_loader, 0):
            label = data['label']
            label = label.view(-1, 1)
            label = torch.LongTensor(label)
            label = torch.zeros(batch_size, 2).scatter_(1, label, 1)
            input_ids = data['input_ids'].to(device, dtype=torch.long)
            attention_mask = data['attention_mask'].to(device, dtype=torch.long)
            token_type_ids = data['token_type_ids'].to(device, dtype=torch.long)
            label = label.to(device, dtype=torch.float)
            outputs = model(input_ids, attention_mask, token_type_ids)
            outputs = outputs.max(1)[1]
            label = label.max(1)[1]
            outputs_and_label_lst.append((outputs, label))
            # print(outputs)
            # print(label)

            # fin_label.extend(label.cpu().detach().numpy().tolist())
            # fin_outputs.extend(torch.sigmoid(outputs.float()).cpu().detach().numpy().tolist())
    if dataset_bili == 0.8:
        wrtie_lst2_file(f"./log/pre/{use_pre_train_model_name}_{model.name}_outputs_and_label_list_{epoch}.txt",outputs_and_label_lst)
    elif dataset_bili == 0.6:
        wrtie_lst2_file(f"./log/pre/{use_pre_train_model_name}_{model.name}_outputs_and_label_list_6_{epoch}.txt",outputs_and_label_lst)
    return outputs.cpu(), label.cpu()

#初始化数据
#device = 'cuda' if torch.cuda.is_available() else 'cpu'
#保存数据，用来绘表
blue = lambda x: '\033[94m' + x + '\033[0m'
loss_list = []
acc_list = []
loss_list_val = []
acc_list_val = []
batch_size = 4
accuracy_list = []
f1_score_micro_list = []
f1_score_macro_list = []

#划分训练集、测试集、验证集
dataset = PhpDataset_cve()
length = len(dataset)
train_size = int(dataset_bili * length)
validate_size = length - train_size
train_set, validate_set = torch.utils.data.random_split(dataset, [train_size, validate_size])
test_set, validate_set = torch.utils.data.random_split(validate_set, [validate_size//2+validate_size%2, validate_size//2])

#DataLoader
training_loader = DataLoader(dataset=train_set, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)
val_loader = DataLoader(dataset=validate_set, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)
testing_loader = DataLoader(dataset=test_set, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)

# dist.init_process_group(backend='nccl')
#可以将model移动到cuda上
gpus= [0, 1, 2, 3, 4, 5, 6, 7]
print("model initing")

# model = BERTClass()
# model = NNModel.CodeBERTClassifer()
# 定义model

if net_id == 0:
    model = BERTClassifer()
elif net_id == 1:
    model = CodeBERTClassifer()
elif net_id == 2:
    model = GRUClassifer()
elif net_id == 3:
    model = TextCNNClassifer()
#model = torch.nn.DataParallel(model.cuda(), device_ids=gpus, output_device=gpus[0])#到多CPU上进行训练,如果使用这个，那么后续保存模型参数时，需要使用torch.save(model.module.state_dict(), 'cls_model.pth')



model = model.to(device)#将模型移动至GPU上
# optimizer = torch.optim.Adam(params=model.parameters(), lr=1e-05)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-05, betas=(0.9, 0.999))#使用Adam优化
# scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
# optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
# scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer, base_lr=0.01, max_lr=0.1)
print("training!!!")
num_batch = len(train_set) / batch_size#训练批数

#开始训练验证，输出数据
#开始训练验证，输出数据
torch.cuda.empty_cache()#释放未使用的内存
for epoch in range(10):
    train(epoch)
    outputs, label = validation(epoch,dataset_bili)
    outputs = np.array(outputs) >= 0.5
    accuracy = metrics.accuracy_score(label, outputs)
    f1_score_micro = metrics.f1_score(label, outputs, average='micro')
    f1_score_macro = metrics.f1_score(label, outputs, average='macro')
    accuracy_list.append(accuracy)
    f1_score_micro_list.append(f1_score_micro)
    f1_score_macro_list.append(f1_score_macro)
