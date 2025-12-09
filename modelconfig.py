Model_list = ['bert-base-cased','bert-base-uncased','codebert-base','codeberta-small-v1']
Network_list = ['BERTClassifer','CodeBERTClassifer','GRUClassifer','TextCNNClassifer']

model_id = 2
net_id = 1


Pre_train_Model_Path = r'/data176/.run/root/mypath/models/'+Model_list[model_id]
dataset_file_path = r'/data176/.run/root/mypath/datasets/PHP-Vulnerability-test-suite-master/'
tmp_model_name = Pre_train_Model_Path.split(r'/')
use_pre_train_model_name = tmp_model_name[-1] if tmp_model_name[-1] != '' else tmp_model_name[-2]
if __name__ == '__main__':
    print(use_pre_train_model_name)