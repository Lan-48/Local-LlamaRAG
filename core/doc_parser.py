# 导入LiteParse本地PDF解析库（本地离线、不用任何云端key，专门解析PDF转markdown）
from liteparse import LiteParse
# Path用来安全处理文件路径，跨mac/windows系统不用手动写/和\，路径容错更强
from pathlib import Path
# 批量函数里生成标准文档对象
from llama_index.core import Document

# 1. 创建LiteParse解析器实例（配置项只能写在构造函数里，不能传给 parse()）
# quiet=True 关闭 liteparse 进度日志；ocr_enabled=False 避免 Tesseract 未安装时报错刷屏
lite_parser = LiteParse(output_format="text", quiet=True, ocr_enabled=False)


def parse_single_file(file_path: str) -> str:
    """
    函数功能：接收文件路径，自动区分PDF/TXT，解析返回纯文本
    输入：文件路径
    输出：纯文本
    """

    # 把传入的字符串路径转为Path对象，方便获取后缀、判断文件
    file_obj = Path(file_path)
    # suffix获取文件后缀（.pdf/.txt），lower()统一小写防止.PDF/.Txt大小写识别失败
    suffix = file_obj.suffix.lower()

    # 分支1：如果是pdf文件，调用liteparse本地解析
    if suffix == ".pdf":
        # parse() 只接收文件路径，返回 ParseResult，文本在 .text 里
        parse_res = lite_parser.parse(file_obj)
        content = parse_res.text
    # 分支2：如果是txt文件，直接读取文件内容
    elif suffix == ".txt":
        # utf-8读取txt文件内容，防止中文乱码
        with open(file_obj, "r", encoding="utf-8") as f:
            content = f.read()
    # Excel预留分支，现阶段跳过，后续开发
    elif suffix in [".xlsx", ".xls"]:
        raise NotImplementedError("Excel解析功能待开发，下一阶段接入openpyxl实现表格解析")
    # 不支持的格式直接抛出提示
    else:
        raise Exception(f"暂时无法解析该文件格式：{suffix}")

    return content


def parse_all_dir(dir_path: str):
    """
    批量遍历目标文件夹下所有子目录，批量解析PDF、TXT
    :param dir_path: 根目录路径，即./docs_upload
    :return: list，列表内每个元素是LlamaIndex需要的Document对象
    """

    dir_obj = Path(dir_path)
    # 定义允许解析的后缀
    allowed_suffixes = {".pdf", ".txt"}
    # 空列表，存储Document对象
    doc_list: list[Document] = []
    # 记录解析失败的文件，最后统一打印
    failed: list[tuple[str, str]] = []
    skipped = 0

    # rglob("*")：递归遍历所有子文件夹下全部文件（自动深入01_xxx、02_xxx子目录）
    for file in dir_obj.rglob("*"):
        # 判断是否是文件，排除文件夹
        if not file.is_file():
            continue

        # 获取文件后缀
        suffix = file.suffix.lower()

        # 场景1：Excel / 不支持格式 → 静默跳过，最后汇总计数
        if suffix in (".xlsx", ".xls") or suffix not in allowed_suffixes:
            skipped += 1
            continue

        # 场景2：支持格式则解析
        try:
            text = parse_single_file(str(file))
            # 空内容视为失败，避免向索引灌入无效文档
            if not text.strip():
                failed.append((file.name, "内容为空"))
                continue
            # 创建标准Document对象，metadata记录来源路径，方便RAG溯源
            doc_list.append(
                Document(text=text, metadata={"file_path": str(file)})
            )
        except Exception as e:
            failed.append((file.name, str(e)))

    # 汇总打印：只保留一行统计 + 失败明细
    print(f"[文档] 成功 {len(doc_list)} | 失败 {len(failed)} | 跳过 {skipped}")
    for name, err in failed:
        print(f"  ✗ {name}: {err}")

    return doc_list


# 程序入口：只有直接运行本py文件时，下面测试代码才执行
if __name__ == "__main__":
    # 1.单个文件测试
    # test_file = "./docs_upload/04_LangChain&LlamaIndex(1txt+1pdf)/LangChain 框架全组件详解.pdf"
    # result_text = parse_single_file(test_file)
    # print("====单个文档解析预览====")
    # print(result_text[:800])

    
    # 2.批量目录测试
    # print("\n====开始批量全目录解析====")
    # all_text = parse_all_dir("./docs_upload")

    # 3.测试批量解析结果(document对象)
    docs = parse_all_dir("./docs_upload")
    # 随便打印第一个文档内容测试
    if docs:
        preview = docs[0].text[:300].replace("\n", " ")
        print(f"[预览] {docs[0].metadata.get('file_path', '')}: {preview}...")
