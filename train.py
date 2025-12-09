import torch
from torch.utils.data import DataLoader
import numpy as np
from sklearn import metrics
from matplotlib import pyplot as plt

import NNModel
from PhpDataSet import PhpDataset
import torch.nn.functional as F

from modelconfig import *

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

        input_ids = data['input_ids'].to(device, dtype=torch.long).cuda(non_blocking=True)
        attention_mask = data['attention_mask'].to(device, dtype=torch.long).cuda(non_blocking=True)
        token_type_ids = data['token_type_ids'].to(device, dtype=torch.long).cuda(non_blocking=True)
        label = label.to(device, dtype=torch.float).cuda(non_blocking=True)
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

            input_ids = data['input_ids'].to(device, dtype=torch.long).cuda(non_blocking=True)
            attention_mask = data['attention_mask'].to(device, dtype=torch.long).cuda(non_blocking=True)
            token_type_ids = data['token_type_ids'].to(device, dtype=torch.long).cuda(non_blocking=True)
            target = label.to(device, dtype=torch.float).cuda(non_blocking=True)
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
    torch.save(model.state_dict(), '%s/%s_%s_cls_model_%d.pth' % ('models',use_pre_train_model_name,model.name,epoch))#这里和上面使用model.DataParallel的多个GPU训练相关

def validation(epoch):
    model.eval()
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
    return outputs.cpu(), label.cpu()

#初始化数据
#device = 'cuda' if torch.cuda.is_available() else 'cpu'
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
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
dataset = PhpDataset()
length = len(dataset)
train_size = int(0.8 * length)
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
    model = NNModel.BERTClassifer()
elif net_id == 1:
    model = NNModel.CodeBERTClassifer()
elif net_id == 3:
    model = NNModel.CodeBERTClassifer()
elif net_id == 4:
    model = NNModel.CodeBERTClassifer()
model.cuda()#将模型移动至GPU上
#model = torch.nn.DataParallel(model.cuda(), device_ids=gpus, output_device=gpus[0])#到多CPU上进行训练,如果使用这个，那么后续保存模型参数时，需要使用torch.save(model.module.state_dict(), 'cls_model.pth')



# optimizer = torch.optim.Adam(params=model.parameters(), lr=1e-05)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-05, betas=(0.9, 0.999))#使用Adam优化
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
    for epoch in range(1):
        outputs, label = validation(epoch)
        outputs = np.array(outputs) >= 0.5
        accuracy = metrics.accuracy_score(label, outputs)
        f1_score_micro = metrics.f1_score(label, outputs, average='micro')
        f1_score_macro = metrics.f1_score(label, outputs, average='macro')
        accuracy_list.append(accuracy)
        f1_score_micro_list.append(f1_score_micro)
        f1_score_macro_list.append(f1_score_macro)

write_to_file(f"{use_pre_train_model_name}_{model.name}_loss_list.txt",loss_list)
write_to_file(f"{use_pre_train_model_name}_{model.name}_acc_list.txt",acc_list)
write_to_file(f"{use_pre_train_model_name}_{model.name}_loss_list_val.txt",loss_list_val)
write_to_file(f"{use_pre_train_model_name}_{model.name}_acc_list_val.txt",acc_list_val)
write_to_file(f"{use_pre_train_model_name}_{model.name}_f1_score_micro_list.txt",f1_score_micro_list)
write_to_file(f"{use_pre_train_model_name}_{model.name}_f1_score_macro_list.txt",f1_score_macro_list)
