import torch
import pandas as pd
import numpy as np
import os
from modelconfig import *

from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import pickle
import numpy as np
from code_pre import code_pre
from transformers import AdamW, AutoModel, AutoTokenizer, AutoConfig,RobertaTokenizer,RobertaModel


# 自定义数据集加载
class PhpDataset(Dataset):
    def __init__(self):
        # 初始化 tokenizer 和模型
        self.tokenizer = AutoTokenizer.from_pretrained(Pre_train_Model_Path)
        self.model = AutoModel.from_pretrained(Pre_train_Model_Path)
        #加载数据集中的php文件
        Negative_Dir_lst = []#阴性
        Positive_Dir_lst = []#阳性
        ok = os.walk(dataset_file_path)
        print(ok)
        for i in ok:
            if 'safe' in str(i[0]):
                if 'unsafe' in str(i[0]):
                    Positive_Dir_lst.append(i[0])
                else:
                    Negative_Dir_lst.append(i[0])
        self.Negative_File_lst = []
        self.Positive_File_lst = []

        for i in Negative_Dir_lst:
            ok = os.listdir(i)
            for j in ok:
                self.Negative_File_lst.append(i+'/'+j)
                
        for i in Positive_Dir_lst:
            ok = os.listdir(i)
            for j in ok:
                self.Positive_File_lst.append(i+'/'+j)
        self.df = self.Positive_File_lst+self.Negative_File_lst

    def __getitem__(self, item):
        with open(self.df[item],'r') as fp:
            data = fp.read()
        data = code_pre(data)

        inputs = self.tokenizer.encode_plus(
            data,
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
            'label': torch.tensor(1 if 'unsafe' in str(self.df[item]) else 0)  # 标签
        }
    def __len__(self):
        return len(self.df)

class PhpDataset_cve(Dataset):
    def __init__(self):
        # 初始化 tokenizer 和模型
        self.tokenizer = AutoTokenizer.from_pretrained(Pre_train_Model_Path)
        self.model = AutoModel.from_pretrained(Pre_train_Model_Path)
        #加载数据集中的php文件
        self.df = []
        Negative_Dir_lst = []#阴性
        Positive_Dir_lst = []#阳性
        
        for root, dirs, files in os.walk('/data176/.run/root/mypath/datasets/cve_dataset/'):
            for file in files:
                if file.lower().endswith(".php"):
                    self.df.append(os.path.abspath(os.path.join(root, file)))


    def __getitem__(self, item):
        with open(self.df[item],'r',encoding='utf-8', errors="replace") as fp:
            data = fp.read()
            data = code_pre(data)
        
        inputs = self.tokenizer.encode_plus(
            data,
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
            'label': torch.tensor(1 if 'nosafe' in str(self.df[item]) else 0)  # 标签
        }
    def __len__(self):
        return len(self.df)

if __name__ == '__main__':#调试一下
    dataset = PhpDataset_cve()
    Negative = 0
    Positive = 0
    for i in range(len(dataset)):
        if dataset[i]['label'] == 1:
            Positive = Positive + 1
        else:
            Negative = Negative + 1
    print(Negative,Positive,Negative+Positive)

