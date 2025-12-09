from tree_sitter import Language, Parser
from transformers import AdamW, AutoModel, AutoTokenizer, AutoConfig
from transformers import T5Tokenizer, T5ForConditionalGeneration

# 加载 CodeT5 的预训练模型和分词器
tokenizer = AutoTokenizer.from_pretrained("/data176/.run/root/mypath/models/codeT5")
model = T5ForConditionalGeneration.from_pretrained("/data176/.run/root/mypath/models/codeT5")

PHP_LANGUAGE = Language('/root/prj/vendor/php.so', 'php_only')

# 初始化解析器
parser = Parser()
parser.set_language(PHP_LANGUAGE)

# 读取 PHP 文件内容
with open('/root/prj/test.php', 'r', encoding='utf-8') as f:
    php_code = f.read()

# 解析代码
tree = parser.parse(bytes(php_code, "utf8"))

# 提取语法树的 S-expression
sexp = tree.root_node.sexp()

# 打印语法树的 S-expression（这一步用于调试）
print(sexp)

# 示例：将语法树转换为 CodeT5 需要的输入格式
# 你需要编写代码将这个树转换为 CodeT5 需要的输入
# 例如，将树的 token 序列化为文本，或者提取某些特定的节点
# 以下仅是一个简单的 token 化示例
tokens = sexp.split()  # 这里的处理方式取决于 CodeT5 对输入的要求
codeT5_input = " ".join(tokens)
# 打印语法树
inputs = tokenizer(codeT5_input, return_tensors="pt", padding=True)

# 获取模型输出
outputs = model.generate(**inputs)

# 解码并打印输出
decoded_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(decoded_output)